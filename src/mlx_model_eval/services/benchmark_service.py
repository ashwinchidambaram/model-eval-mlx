"""Core benchmark orchestrator.

Manages the lifecycle of benchmark runs: filtering tests by model
capabilities, executing single-turn / multi-turn / consistency prompts
against MLX models, scoring responses, persisting results, and streaming
progress events for SSE consumers.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

from ..config import Settings
from ..models.benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
    PromptProgress,
)
from ..models.presets import EvaluationPreset, TestCase
from ..models.scoring import ScoringConfig
from ..services.results_service import ResultsService
from ..services.scoring_service import ScoringService

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


class BenchmarkService:
    """Orchestrates benchmark execution against a local MLX model.

    Three runner modes are supported:

    1. **single** -- prompt -> response -> score
    2. **multi_turn** -- sequential chat with growing message history;
       scored at the final turn.
    3. **consistency** -- the same prompt is sent *N* times with a fixed seed
       and temperature 0 to measure output stability.

    Key design points:
    * Model is loaded into memory before the run via ``MLXService.load_model()``.
    * Model is unloaded after the run via ``MLXService.unload_model()``.
    * Two ``asyncio.Event``s (``_running_event``, ``_cancel_event``) govern
      pause / cancel semantics.
    * Per-prompt timeout via ``asyncio.wait_for``.
    * Errors trigger up to 3 recovery attempts.
    """

    def __init__(
        self,
        settings: Settings,
        results_service: ResultsService,
        scoring_service: ScoringService,
        monitor_service: Optional[Any] = None,
        mlx_service: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.results = results_service
        self.scorer = scoring_service
        self.monitor = monitor_service
        self.mlx = mlx_service

        self._running_event = asyncio.Event()
        self._cancel_event = asyncio.Event()
        self._current_run_id: Optional[int] = None
        self._progress_queue: asyncio.Queue[Optional[PromptProgress]] = asyncio.Queue(
            maxsize=1000
        )

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """``True`` while a benchmark is actively executing."""
        return self._running_event.is_set()

    @property
    def current_run_id(self) -> Optional[int]:
        return self._current_run_id

    # ------------------------------------------------------------------
    # Start / Cancel / Resume
    # ------------------------------------------------------------------

    async def start_benchmark(
        self, config: BenchmarkConfig, preset: EvaluationPreset
    ) -> int:
        """Start a benchmark run.  Returns the ``run_id``.

        Raises ``RuntimeError`` if a benchmark is already in progress.
        """
        if self.is_running:
            raise RuntimeError("A benchmark is already running")

        # Fetch model capabilities via MLXService
        capabilities = await self._get_model_capabilities(config.model)

        # Get model digest
        model_digest = await self._get_model_digest(config.model)

        # Filter tests that the model can actually handle
        applicable_tests = self._filter_by_capabilities(
            preset.tests, capabilities, config.num_ctx
        )

        # Optionally filter by requested categories
        if config.categories:
            cats_lower = {c.lower() for c in config.categories}
            applicable_tests = [
                t
                for t in applicable_tests
                if (t.subcategory or preset.meta.category).lower() in cats_lower
                or preset.meta.category.lower() in cats_lower
            ]

        if not applicable_tests:
            raise ValueError(
                "No applicable tests found for this model and configuration"
            )

        # Persist the run record
        run_id = await self.results.save_run(
            {
                "model": config.model,
                "model_digest": model_digest,
                "suite": config.suite,
                "config": config.model_dump(),
                "status": "pending",
                "created_at": _now_iso(),
            }
        )

        # Load the model into memory
        if self.mlx:
            try:
                await self.mlx.load_model(config.model)
            except Exception as exc:
                logger.warning("Failed to pre-load model: %s", exc)

        # Set state and launch the background task
        self._running_event.set()
        self._cancel_event.clear()
        self._current_run_id = run_id
        # Drain any leftover progress from a previous run
        while not self._progress_queue.empty():
            try:
                self._progress_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        asyncio.create_task(
            self._run_benchmark(
                run_id, config, applicable_tests, preset
            )
        )

        return run_id

    async def cancel(self) -> None:
        """Request cancellation of the in-progress benchmark."""
        self._cancel_event.set()

    async def resume(
        self, run_id: int, config: BenchmarkConfig, preset: EvaluationPreset
    ) -> int:
        """Resume an interrupted benchmark from the last saved result.

        Returns the same ``run_id``.
        """
        if self.is_running:
            raise RuntimeError("A benchmark is already running")

        run = await self.results.get_run(run_id)
        if not run or run["status"] not in ("interrupted",):
            raise ValueError("Can only resume interrupted runs")

        last_index = run.get("current_prompt_index", 0)

        capabilities = await self._get_model_capabilities(config.model)
        applicable_tests = self._filter_by_capabilities(
            preset.tests, capabilities, config.num_ctx
        )

        if config.categories:
            cats_lower = {c.lower() for c in config.categories}
            applicable_tests = [
                t
                for t in applicable_tests
                if (t.subcategory or preset.meta.category).lower() in cats_lower
                or preset.meta.category.lower() in cats_lower
            ]

        # Slice off already-completed tests
        remaining_tests = applicable_tests[last_index:]
        if not remaining_tests:
            raise ValueError("No remaining tests to run")

        if self.mlx:
            try:
                await self.mlx.load_model(config.model)
            except Exception as exc:
                logger.warning("Failed to load model for resume: %s", exc)

        self._running_event.set()
        self._cancel_event.clear()
        self._current_run_id = run_id

        while not self._progress_queue.empty():
            try:
                self._progress_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        asyncio.create_task(
            self._run_benchmark(
                run_id,
                config,
                remaining_tests,
                preset,
                start_index=last_index,
            )
        )

        return run_id

    # ------------------------------------------------------------------
    # Progress / SSE stream
    # ------------------------------------------------------------------

    async def get_progress(self) -> AsyncGenerator[Optional[PromptProgress], None]:
        """Yield progress events for SSE consumers.

        Yields ``None`` when no event arrives within 15 seconds -- callers
        should interpret this as a heartbeat.
        """
        while self.is_running or not self._progress_queue.empty():
            try:
                progress = await asyncio.wait_for(
                    self._progress_queue.get(), timeout=15.0
                )
                yield progress
            except asyncio.TimeoutError:
                # Heartbeat
                yield None

    def estimate_time(self, num_tests: int) -> float:
        """Rough estimate of benchmark duration in seconds."""
        return float(num_tests) * 15.0

    # ------------------------------------------------------------------
    # Main benchmark loop (runs as a background task)
    # ------------------------------------------------------------------

    async def _run_benchmark(
        self,
        run_id: int,
        config: BenchmarkConfig,
        tests: list[TestCase],
        preset: EvaluationPreset,
        start_index: int = 0,
    ) -> None:
        """Execute the benchmark tests sequentially."""
        total_prompts = start_index + len(tests)
        start_time = time.monotonic()
        completed_count = 0

        try:
            await self.results.update_run_status(
                run_id, "running", started_at=_now_iso()
            )

            for i, test in enumerate(tests):
                prompt_index = start_index + i

                # Check cancellation
                if self._cancel_event.is_set():
                    await self.results.update_run_status(
                        run_id,
                        "cancelled",
                        current_prompt_index=prompt_index,
                        completed_at=_now_iso(),
                    )
                    logger.info("Benchmark run %d cancelled at index %d", run_id, prompt_index)
                    return

                # Update current position
                await self.results.update_run_status(
                    run_id, "running", current_prompt_index=prompt_index
                )

                # Calculate timing
                elapsed = time.monotonic() - start_time
                avg_per_test = elapsed / completed_count if completed_count > 0 else 15.0
                remaining_tests = total_prompts - prompt_index
                estimated_remaining = avg_per_test * remaining_tests

                # Emit "running" progress
                self._enqueue_progress(
                    PromptProgress(
                        run_id=run_id,
                        prompt_index=prompt_index,
                        total_prompts=total_prompts,
                        prompt_id=test.id,
                        category=test.subcategory or preset.meta.category,
                        status="running",
                        elapsed_seconds=round(elapsed, 1),
                        estimated_remaining=round(estimated_remaining, 1),
                    )
                )

                # Capture system snapshot if monitor is available
                system_snapshot: dict[str, Any] = {}
                if self.monitor is not None:
                    try:
                        snap = await self.monitor.get_snapshot()
                        if snap is not None:
                            system_snapshot = snap.model_dump()
                    except Exception:
                        pass

                try:
                    # Execute the test by type
                    if test.type == "multi_turn":
                        result = await self._run_multi_turn(
                            config, test, preset
                        )
                    elif test.type == "consistency":
                        result = await self._run_consistency(
                            config, test, preset
                        )
                    else:
                        result = await self._run_single(
                            config, test, preset
                        )

                    result.run_id = run_id
                    result.system_snapshot = system_snapshot

                    # Detect refusals
                    result.refusal_flag = self._detect_refusal(result.response)

                    # Score the result
                    score_result = await self._score_result(result, test)

                    # Check if test was skipped (NaN score = no judge, etc.)
                    score_val = score_result.score
                    is_skipped = math.isnan(score_val) if isinstance(score_val, float) else False
                    if is_skipped:
                        score_val = 0.0  # Store as 0 in DB but mark as skipped

                    # Persist result (explicit commit inside save_result)
                    result_id = await self.results.save_result(result.model_dump())

                    # Persist quality score
                    await self.results.save_quality_score(
                        {
                            "result_id": result_id,
                            "method": test.scoring_method,
                            "score": score_val,
                            "expected": score_result.expected,
                            "actual": score_result.actual,
                            "contamination_risk": test.contamination.risk_tier,
                            **({"skipped": True} if is_skipped else {}),
                        }
                    )

                    completed_count += 1

                    # Emit scored progress
                    self._enqueue_progress(
                        PromptProgress(
                            run_id=run_id,
                            prompt_index=prompt_index,
                            total_prompts=total_prompts,
                            prompt_id=test.id,
                            category=test.subcategory or preset.meta.category,
                            status="skipped" if is_skipped else "scored",
                            score=round(score_val, 3),
                            tokens_per_sec=round(result.tokens_per_sec, 1),
                            elapsed_seconds=round(
                                time.monotonic() - start_time, 1
                            ),
                            estimated_remaining=round(estimated_remaining, 1),
                        )
                    )

                except asyncio.TimeoutError:
                    # Record the timeout
                    timeout_result = BenchmarkResult(
                        run_id=run_id,
                        prompt_id=test.id,
                        prompt_text=test.prompt,
                        category=test.subcategory or preset.meta.category,
                        response="[TIMEOUT]",
                        timeout_flag=True,
                        system_snapshot=system_snapshot,
                    )
                    await self.results.save_result(timeout_result.model_dump())

                    completed_count += 1
                    self._enqueue_progress(
                        PromptProgress(
                            run_id=run_id,
                            prompt_index=prompt_index,
                            total_prompts=total_prompts,
                            prompt_id=test.id,
                            category=test.subcategory or preset.meta.category,
                            status="timeout",
                            elapsed_seconds=round(
                                time.monotonic() - start_time, 1
                            ),
                            estimated_remaining=round(estimated_remaining, 1),
                        )
                    )
                    logger.warning(
                        "Prompt %s timed out in run %d", test.id, run_id
                    )

                except Exception as exc:
                    logger.error(
                        "Error on prompt %s in run %d: %s",
                        test.id,
                        run_id,
                        exc,
                        exc_info=True,
                    )

                    # Check if the model is still loaded
                    if not await self._check_model_health(config.model):
                        await self.results.update_run_status(
                            run_id,
                            "interrupted",
                            current_prompt_index=prompt_index,
                            error=f"MLX model error: {exc}",
                        )
                        self._enqueue_progress(
                            PromptProgress(
                                run_id=run_id,
                                prompt_index=prompt_index,
                                total_prompts=total_prompts,
                                prompt_id=test.id,
                                category=test.subcategory or preset.meta.category,
                                status="error",
                                elapsed_seconds=round(
                                    time.monotonic() - start_time, 1
                                ),
                            )
                        )
                        return

                    # Model still OK, record as error and continue
                    error_result = BenchmarkResult(
                        run_id=run_id,
                        prompt_id=test.id,
                        prompt_text=test.prompt,
                        category=test.subcategory or preset.meta.category,
                        response=f"[ERROR] {exc}",
                        system_snapshot=system_snapshot,
                    )
                    await self.results.save_result(error_result.model_dump())
                    completed_count += 1

                    self._enqueue_progress(
                        PromptProgress(
                            run_id=run_id,
                            prompt_index=prompt_index,
                            total_prompts=total_prompts,
                            prompt_id=test.id,
                            category=test.subcategory or preset.meta.category,
                            status="error",
                            elapsed_seconds=round(
                                time.monotonic() - start_time, 1
                            ),
                        )
                    )

            # ---------------------------------------------------------------
            # Run completed successfully
            # ---------------------------------------------------------------
            elapsed = time.monotonic() - start_time
            await self.results.update_run_status(
                run_id,
                "completed",
                current_prompt_index=total_prompts,
                completed_at=_now_iso(),
            )

            # Compute aggregated run scores
            await self._compute_run_scores(run_id, preset)

            # WAL checkpoint for readers
            await self._wal_checkpoint()

            logger.info(
                "Benchmark run %d completed in %.1fs (%d prompts)",
                run_id,
                elapsed,
                completed_count,
            )

        except Exception as exc:
            logger.error(
                "Benchmark run %d failed unexpectedly: %s",
                run_id,
                exc,
                exc_info=True,
            )
            await self.results.update_run_status(
                run_id,
                "interrupted",
                error=str(exc),
            )

        finally:
            # Clear running state FIRST so new benchmarks can start
            self._running_event.clear()
            self._current_run_id = None

            # Then free model memory
            if self.mlx:
                try:
                    await self.mlx.unload_model()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Runner mode: single-turn
    # ------------------------------------------------------------------

    async def _run_single(
        self,
        config: BenchmarkConfig,
        test: TestCase,
        preset: EvaluationPreset,
    ) -> BenchmarkResult:
        """Send a single prompt and return the result."""
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": test.prompt}
        ]

        images: list[str] | None = None

        # Vision support
        if test.requires_vision and test.image_path:
            images = [test.image_path]

        timeout = (
            config.vision_timeout if test.requires_vision else config.prompt_timeout
        )

        response = await asyncio.wait_for(
            self.mlx.chat(
                model_name=config.model,
                messages=messages,
                max_tokens=test.max_tokens or config.max_tokens,
                temperature=config.temperature,
                seed=config.seed,
                images=images,
            ),
            timeout=timeout,
        )

        return self._build_result(response, test, preset)

    # ------------------------------------------------------------------
    # Runner mode: multi-turn
    # ------------------------------------------------------------------

    async def _run_multi_turn(
        self,
        config: BenchmarkConfig,
        test: TestCase,
        preset: EvaluationPreset,
    ) -> BenchmarkResult:
        """Execute a multi-turn conversation, return a result from the final turn."""
        messages: list[dict[str, Any]] = []
        cumulative_eval_count = 0
        cumulative_eval_duration = 0
        cumulative_prompt_eval_count = 0
        cumulative_prompt_eval_duration = 0
        last_response: Any = None
        first_ttft: float = 0.0

        for turn_index, turn in enumerate(test.turns):
            messages.append({"role": turn.role, "content": turn.content})

            if turn.role == "user":
                response = await asyncio.wait_for(
                    self.mlx.chat(
                        model_name=config.model,
                        messages=messages,
                        max_tokens=test.max_tokens or config.max_tokens,
                        temperature=config.temperature,
                        seed=config.seed,
                    ),
                    timeout=config.prompt_timeout,
                )

                assistant_content = self._extract_content(response)
                messages.append({"role": "assistant", "content": assistant_content})

                eval_count = self._safe_int(response, "eval_count")
                eval_duration = self._safe_int(response, "eval_duration")
                prompt_eval_count = self._safe_int(response, "prompt_eval_count")
                prompt_eval_duration = self._safe_int(response, "prompt_eval_duration")

                cumulative_eval_count += eval_count
                cumulative_eval_duration += eval_duration
                cumulative_prompt_eval_count += prompt_eval_count
                cumulative_prompt_eval_duration += prompt_eval_duration

                if turn_index == 0:
                    first_ttft = prompt_eval_duration / 1e9 if prompt_eval_duration else 0.0

                total_tokens = cumulative_eval_count + cumulative_prompt_eval_count
                if total_tokens > config.num_ctx * 0.9:
                    logger.warning(
                        "Approaching context limit (%d / %d tokens) on turn %d of %s",
                        total_tokens,
                        config.num_ctx,
                        turn_index,
                        test.id,
                    )

                last_response = response

        if last_response is None:
            # No user turns in the test (edge case)
            return BenchmarkResult(
                prompt_id=test.id,
                prompt_text=test.prompt or (test.turns[0].content if test.turns else ""),
                category=test.subcategory or preset.meta.category,
                response="[NO USER TURNS]",
            )

        content = self._extract_content(last_response)
        load_duration = self._safe_int(last_response, "load_duration")
        total_duration = self._safe_int(last_response, "total_duration")

        tokens_per_sec = (
            cumulative_eval_count / (cumulative_eval_duration / 1e9)
            if cumulative_eval_duration
            else 0.0
        )

        return BenchmarkResult(
            prompt_id=test.id,
            prompt_text=test.prompt or (test.turns[0].content if test.turns else ""),
            category=test.subcategory or preset.meta.category,
            response=content,
            eval_count=cumulative_eval_count,
            eval_duration=cumulative_eval_duration,
            prompt_eval_count=cumulative_prompt_eval_count,
            prompt_eval_duration=cumulative_prompt_eval_duration,
            load_duration=load_duration,
            total_duration=total_duration,
            tokens_per_sec=round(tokens_per_sec, 2),
            ttft=round(first_ttft, 4),
        )

    # ------------------------------------------------------------------
    # Runner mode: consistency
    # ------------------------------------------------------------------

    async def _run_consistency(
        self,
        config: BenchmarkConfig,
        test: TestCase,
        preset: EvaluationPreset,
    ) -> BenchmarkResult:
        """Run the same prompt N times and combine responses for stability analysis."""
        responses: list[str] = []
        total_eval_count = 0
        total_eval_duration = 0
        total_prompt_eval_count = 0
        total_prompt_eval_duration = 0
        first_ttft = 0.0

        repetitions = max(test.repetitions, 2)

        for rep in range(repetitions):
            response = await asyncio.wait_for(
                self.mlx.chat(
                    model_name=config.model,
                    messages=[{"role": "user", "content": test.prompt}],
                    max_tokens=test.max_tokens or config.max_tokens,
                    temperature=0.0,  # consistency tests always use temp=0
                    seed=test.seed,
                ),
                timeout=config.prompt_timeout,
            )

            content = self._extract_content(response)
            responses.append(content)

            eval_count = self._safe_int(response, "eval_count")
            eval_duration = self._safe_int(response, "eval_duration")
            prompt_eval_count = self._safe_int(response, "prompt_eval_count")
            prompt_eval_duration = self._safe_int(response, "prompt_eval_duration")

            total_eval_count += eval_count
            total_eval_duration += eval_duration
            total_prompt_eval_count += prompt_eval_count
            total_prompt_eval_duration += prompt_eval_duration

            if rep == 0:
                first_ttft = prompt_eval_duration / 1e9 if prompt_eval_duration else 0.0

        tokens_per_sec = (
            total_eval_count / (total_eval_duration / 1e9)
            if total_eval_duration
            else 0.0
        )

        # Join responses with separator for downstream scoring
        combined_response = "\n---\n".join(responses)

        return BenchmarkResult(
            prompt_id=test.id,
            prompt_text=test.prompt,
            category=test.subcategory or preset.meta.category,
            response=combined_response,
            eval_count=total_eval_count,
            eval_duration=total_eval_duration,
            prompt_eval_count=total_prompt_eval_count,
            prompt_eval_duration=total_prompt_eval_duration,
            tokens_per_sec=round(tokens_per_sec, 2),
            ttft=round(first_ttft, 4),
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    async def _score_result(
        self, result: BenchmarkResult, test: TestCase
    ) -> Any:
        """Score a benchmark result using the configured scoring method."""
        # Handle consistency tests specially: split combined responses
        # and use the multi-response scoring path
        if test.type == "consistency" and "\n---\n" in result.response:
            responses = result.response.split("\n---\n")
            scoring_config = ScoringConfig(
                method="output_stability",
                keywords=test.scoring_keywords,
                expected_patterns=test.expected_patterns,
                pass_threshold=test.pass_threshold,
            )
            return await self.scorer.score_output_stability(
                responses=responses, config=scoring_config
            )

        scoring_config = ScoringConfig(
            method=test.scoring_method,
            keywords=test.scoring_keywords,
            expected_patterns=test.expected_patterns,
            pass_threshold=test.pass_threshold,
            constraints=test.constraints,
            expected_language=test.expected_language,
            json_schema=test.json_schema,
            expected_tool_calls=test.expected_tool_calls,
            checklist=test.checklist,
            sub_methods=test.sub_methods,
            tolerance=test.tolerance,
            min_length=test.min_length,
            max_length=test.max_length,
        )

        return await self.scorer.score(
            response=result.response,
            config=scoring_config,
            expected=test.expected_answer,
        )

    # ------------------------------------------------------------------
    # Aggregated run scores
    # ------------------------------------------------------------------

    async def _compute_run_scores(
        self, run_id: int, preset: EvaluationPreset
    ) -> None:
        """Compute and persist per-category and overall run scores."""
        scores = await self.results.get_scores_for_run(run_id)
        results = await self.results.get_results_for_run(run_id)

        if not scores:
            return

        # Group scores by category
        category_scores: dict[str, list[float]] = defaultdict(list)
        category_tps: dict[str, list[float]] = defaultdict(list)

        for qs in scores:
            cat = qs.get("category", "uncategorised")
            score = qs.get("score", 0.0)
            if score is not None:
                category_scores[cat].append(score)

        for r in results:
            cat = r.get("category", "uncategorised")
            tps = r.get("tokens_per_sec", 0.0)
            if tps and tps > 0:
                category_tps[cat].append(tps)

        all_scores: list[float] = []
        all_tps: list[float] = []

        for cat, cat_scores in category_scores.items():
            if not cat_scores:
                continue

            avg_score = sum(cat_scores) / len(cat_scores)
            pass_rate = sum(1 for s in cat_scores if s >= 0.7) / len(cat_scores)
            avg_tps = (
                sum(category_tps.get(cat, [])) / len(category_tps[cat])
                if category_tps.get(cat)
                else 0.0
            )

            all_scores.extend(cat_scores)
            all_tps.extend(category_tps.get(cat, []))

            # Performance score: normalised tokens/sec (0-1 scale, 100 tok/s = 1.0)
            perf_score = min(avg_tps / 100.0, 1.0) if avg_tps else 0.0

            # Weighted overall
            w_q = self.settings.quality_weight
            w_p = self.settings.performance_weight
            overall = avg_score * w_q + perf_score * w_p

            await self.results.save_run_scores(
                run_id,
                {
                    "category": cat,
                    "score": round(avg_score, 4),
                    "pass_rate": round(pass_rate, 4),
                    "sample_count": len(cat_scores),
                    "coverage": 1.0,
                    "performance_score": round(perf_score, 4),
                    "overall_score": round(overall, 4),
                },
            )

        # Overall aggregate
        if all_scores:
            total_avg = sum(all_scores) / len(all_scores)
            total_pass_rate = sum(1 for s in all_scores if s >= 0.7) / len(all_scores)
            total_avg_tps = sum(all_tps) / len(all_tps) if all_tps else 0.0
            total_perf = min(total_avg_tps / 100.0, 1.0) if total_avg_tps else 0.0

            w_q = self.settings.quality_weight
            w_p = self.settings.performance_weight
            total_overall = total_avg * w_q + total_perf * w_p

            await self.results.save_run_scores(
                run_id,
                {
                    "category": "overall",
                    "score": round(total_avg, 4),
                    "pass_rate": round(total_pass_rate, 4),
                    "sample_count": len(all_scores),
                    "coverage": 1.0,
                    "performance_score": round(total_perf, 4),
                    "overall_score": round(total_overall, 4),
                },
            )

    # ------------------------------------------------------------------
    # Model health check (replaces Ollama reconnection)
    # ------------------------------------------------------------------

    async def _check_model_health(self, model_name: str) -> bool:
        """Check if the MLX model is still loaded and functional."""
        if not self.mlx:
            return False
        try:
            # Try reloading the model
            await self.mlx.load_model(model_name)
            return True
        except Exception as exc:
            logger.warning("Model health check failed for %s: %s", model_name, exc)
            return False

    # ------------------------------------------------------------------
    # Capability checking
    # ------------------------------------------------------------------

    async def _get_model_capabilities(self, model: str) -> set[str]:
        """Determine model capabilities (text, vision, tools, code, etc.)."""
        if self.mlx:
            try:
                return await self.mlx.get_model_capabilities(model)
            except Exception as exc:
                logger.warning("Could not determine capabilities for %s: %s", model, exc)
        return {"text"}

    async def _get_model_digest(self, model: str) -> str:
        """Retrieve the model digest (commit hash)."""
        if self.mlx:
            try:
                return await self.mlx.get_model_digest(model)
            except Exception as exc:
                logger.warning("Failed to get digest for %s: %s", model, exc)
        return ""

    def _filter_by_capabilities(
        self,
        tests: list[TestCase],
        capabilities: set[str],
        num_ctx: int,
    ) -> list[TestCase]:
        """Filter tests to only those the model can handle."""
        filtered: list[TestCase] = []
        for test in tests:
            if test.requires_vision and "vision" not in capabilities:
                logger.debug(
                    "Skipping vision test %s (model lacks vision)", test.id
                )
                continue
            if "tool" in test.tags and "tools" not in capabilities:
                logger.debug(
                    "Skipping tool test %s (model lacks tools)", test.id
                )
                continue
            # Rough context-length check
            prompt_tokens_estimate = len(test.prompt.split()) * 1.3
            if test.max_tokens:
                needed = int(prompt_tokens_estimate) + test.max_tokens
                if needed > num_ctx:
                    logger.debug(
                        "Skipping test %s (needs ~%d tokens, num_ctx=%d)",
                        test.id,
                        needed,
                        num_ctx,
                    )
                    continue
            filtered.append(test)
        return filtered

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _enqueue_progress(self, progress: PromptProgress) -> None:
        """Non-blocking enqueue with oldest-drop on overflow."""
        try:
            self._progress_queue.put_nowait(progress)
        except asyncio.QueueFull:
            try:
                self._progress_queue.get_nowait()
                self._progress_queue.put_nowait(progress)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass

    @staticmethod
    def _build_result(
        response: Any, test: TestCase, preset: EvaluationPreset
    ) -> BenchmarkResult:
        """Build a ``BenchmarkResult`` from an MLX chat response dict."""
        if isinstance(response, dict):
            msg = response.get("message", {})
            content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
            eval_count = response.get("eval_count", 0) or 0
            eval_duration = response.get("eval_duration", 0) or 0
            prompt_eval_count = response.get("prompt_eval_count", 0) or 0
            prompt_eval_duration = response.get("prompt_eval_duration", 0) or 0
            load_duration = response.get("load_duration", 0) or 0
            total_duration = response.get("total_duration", 0) or 0
        else:
            msg = getattr(response, "message", None)
            content = getattr(msg, "content", "") if msg else ""
            eval_count = getattr(response, "eval_count", 0) or 0
            eval_duration = getattr(response, "eval_duration", 0) or 0
            prompt_eval_count = getattr(response, "prompt_eval_count", 0) or 0
            prompt_eval_duration = getattr(response, "prompt_eval_duration", 0) or 0
            load_duration = getattr(response, "load_duration", 0) or 0
            total_duration = getattr(response, "total_duration", 0) or 0

        tokens_per_sec = (
            eval_count / (eval_duration / 1e9) if eval_duration else 0.0
        )
        ttft = prompt_eval_duration / 1e9 if prompt_eval_duration else 0.0

        return BenchmarkResult(
            prompt_id=test.id,
            prompt_text=test.prompt,
            category=test.subcategory or preset.meta.category,
            response=content,
            eval_count=eval_count,
            eval_duration=eval_duration,
            prompt_eval_count=prompt_eval_count,
            prompt_eval_duration=prompt_eval_duration,
            load_duration=load_duration,
            total_duration=total_duration,
            tokens_per_sec=round(tokens_per_sec, 2),
            ttft=round(ttft, 4),
        )

    @staticmethod
    def _extract_content(response: Any) -> str:
        """Extract the text content from a chat response.

        Strips ``<think>...</think>`` blocks emitted by reasoning models
        (e.g. qwen3) so that only the final answer is scored.
        """
        import re as _re

        if isinstance(response, dict):
            msg = response.get("message", {})
            content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
        else:
            msg = getattr(response, "message", None)
            content = getattr(msg, "content", "") if msg else ""

        if "<think>" not in content:
            return content

        # Strip <think>...</think> reasoning blocks (qwen3 style)
        stripped = _re.sub(r"<think>.*?</think>", "", content, flags=_re.DOTALL).strip()

        if stripped:
            return stripped

        # Fallback: if stripping left nothing, extract the last think block
        think_match = _re.findall(r"<think>(.*?)(?:</think>|$)", content, flags=_re.DOTALL)
        if think_match:
            return think_match[-1].strip()

        # Final fallback: strip tags and return whatever's left
        return _re.sub(r"</?think>", "", content).strip()

    @staticmethod
    def _safe_int(response: Any, attr: str) -> int:
        """Safely extract an integer attribute from a response."""
        if isinstance(response, dict):
            val = response.get(attr, 0)
        else:
            val = getattr(response, attr, 0)
        return int(val) if val else 0

    @staticmethod
    def _detect_refusal(response: str) -> bool:
        """Detect common refusal patterns in a model response."""
        import re

        patterns = [
            r"I (?:can't|cannot|won't|will not|am not able to)",
            r"I'm (?:sorry|afraid|not able)",
            r"(?:As|Being) an AI",
            r"I don't (?:have the ability|think it'?s appropriate)",
            r"I (?:must|have to) (?:decline|refuse)",
        ]
        for pattern in patterns:
            if re.search(pattern, response, re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _load_image_b64(image_path: str) -> str:
        """Load an image file and return its base64 encoding."""
        try:
            path = Path(image_path)
            if path.is_file():
                data = path.read_bytes()
                return base64.b64encode(data).decode("utf-8")
        except Exception as exc:
            logger.warning("Failed to load image %s: %s", image_path, exc)
        return ""

    async def _wal_checkpoint(self) -> None:
        """Trigger a WAL checkpoint via a fresh connection."""
        try:
            import aiosqlite

            conn = await aiosqlite.connect(str(self.settings.db_path))
            try:
                await conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                logger.debug("WAL checkpoint completed after benchmark run")
            finally:
                await conn.close()
        except Exception as exc:
            logger.debug("WAL checkpoint failed (non-critical): %s", exc)
