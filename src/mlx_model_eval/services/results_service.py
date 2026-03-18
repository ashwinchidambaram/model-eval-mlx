"""Database CRUD service for benchmark runs, results, and scores."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import aiosqlite

logger = logging.getLogger(__name__)


class ResultsService:
    """Async CRUD operations for benchmark results using parameterized SQL."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    # ------------------------------------------------------------------
    # Connection helper
    # ------------------------------------------------------------------

    async def _connect(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode = WAL")
        await conn.execute("PRAGMA busy_timeout = 5000")
        await conn.execute("PRAGMA foreign_keys = ON")
        await conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    @staticmethod
    def _row_to_dict(row: aiosqlite.Row | None) -> dict[str, Any] | None:
        """Convert an aiosqlite.Row to a plain dict, returning None if row is None."""
        if row is None:
            return None
        return dict(row)

    @staticmethod
    def _rows_to_list(rows: list[aiosqlite.Row]) -> list[dict[str, Any]]:
        """Convert a list of aiosqlite.Row to a list of dicts."""
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Benchmark Runs
    # ------------------------------------------------------------------

    async def save_run(self, run: dict[str, Any]) -> int:
        """Insert a new benchmark run and return its id."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                INSERT INTO benchmark_runs
                    (model, model_digest, suite, config, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run.get("model", ""),
                    run.get("model_digest", ""),
                    run.get("suite", ""),
                    json.dumps(run.get("config", {})),
                    run.get("status", "pending"),
                    run.get("created_at", datetime.now(UTC).isoformat()),
                ),
            )
            await conn.commit()
            return cursor.lastrowid or 0
        finally:
            await conn.close()

    async def update_run_status(self, run_id: int, status: str, **kwargs: Any) -> None:
        """Update a benchmark run's status and optional extra fields."""
        conn = await self._connect()
        try:
            # Build dynamic SET clause from kwargs
            set_parts = ["status = ?"]
            params: list[Any] = [status]

            allowed_fields = {
                "current_prompt_index",
                "started_at",
                "completed_at",
                "error",
            }

            for key, value in kwargs.items():
                if key in allowed_fields:
                    set_parts.append(f"{key} = ?")
                    params.append(value)

            # Auto-set timestamps based on status
            if status == "running" and "started_at" not in kwargs:
                set_parts.append("started_at = ?")
                params.append(datetime.now(UTC).isoformat())
            elif status in ("completed", "failed") and "completed_at" not in kwargs:
                set_parts.append("completed_at = ?")
                params.append(datetime.now(UTC).isoformat())

            params.append(run_id)

            await conn.execute(
                f"UPDATE benchmark_runs SET {', '.join(set_parts)} WHERE id = ?",
                params,
            )
            await conn.commit()
        finally:
            await conn.close()

    async def get_run(self, run_id: int) -> dict[str, Any] | None:
        """Fetch a single benchmark run by id."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM benchmark_runs WHERE id = ?", (run_id,)
            )
            row = await cursor.fetchone()
            result = self._row_to_dict(row)
            if result and result.get("config"):
                try:
                    result["config"] = json.loads(result["config"])
                except (json.JSONDecodeError, TypeError):
                    pass
            return result
        finally:
            await conn.close()

    async def get_runs(
        self, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        """Fetch benchmark runs with pagination, newest first."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
            rows = await cursor.fetchall()
            results = self._rows_to_list(rows)
            for r in results:
                if r.get("config"):
                    try:
                        r["config"] = json.loads(r["config"])
                    except (json.JSONDecodeError, TypeError):
                        pass
            return results
        finally:
            await conn.close()

    async def get_runs_for_model(self, model: str) -> list[dict[str, Any]]:
        """Fetch all runs for a specific model, newest first."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM benchmark_runs WHERE model = ? ORDER BY created_at DESC",
                (model,),
            )
            rows = await cursor.fetchall()
            results = self._rows_to_list(rows)
            for r in results:
                if r.get("config"):
                    try:
                        r["config"] = json.loads(r["config"])
                    except (json.JSONDecodeError, TypeError):
                        pass
            return results
        finally:
            await conn.close()

    async def delete_run(self, run_id: int) -> None:
        """Delete a benchmark run and all associated results/scores (via CASCADE)."""
        conn = await self._connect()
        try:
            await conn.execute(
                "DELETE FROM benchmark_runs WHERE id = ?", (run_id,)
            )
            await conn.commit()
        finally:
            await conn.close()

    # ------------------------------------------------------------------
    # Benchmark Results
    # ------------------------------------------------------------------

    async def save_result(self, result: dict[str, Any]) -> int:
        """Insert a single benchmark result and return its id."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                INSERT INTO benchmark_results
                    (run_id, prompt_id, prompt_text, category, response,
                     eval_count, eval_duration, prompt_eval_count,
                     prompt_eval_duration, load_duration, total_duration,
                     tokens_per_sec, ttft, system_snapshot,
                     timeout_flag, refusal_flag)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.get("run_id"),
                    result.get("prompt_id", ""),
                    result.get("prompt_text", ""),
                    result.get("category", ""),
                    result.get("response", ""),
                    result.get("eval_count", 0),
                    result.get("eval_duration", 0),
                    result.get("prompt_eval_count", 0),
                    result.get("prompt_eval_duration", 0),
                    result.get("load_duration", 0),
                    result.get("total_duration", 0),
                    result.get("tokens_per_sec", 0.0),
                    result.get("ttft", 0.0),
                    json.dumps(result.get("system_snapshot", {})),
                    1 if result.get("timeout_flag") else 0,
                    1 if result.get("refusal_flag") else 0,
                ),
            )
            await conn.commit()
            return cursor.lastrowid or 0
        finally:
            await conn.close()

    async def get_results_for_run(self, run_id: int) -> list[dict[str, Any]]:
        """Fetch all benchmark results for a run."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM benchmark_results WHERE run_id = ? ORDER BY id",
                (run_id,),
            )
            rows = await cursor.fetchall()
            results = self._rows_to_list(rows)
            for r in results:
                if r.get("system_snapshot"):
                    try:
                        r["system_snapshot"] = json.loads(r["system_snapshot"])
                    except (json.JSONDecodeError, TypeError):
                        pass
            return results
        finally:
            await conn.close()

    # ------------------------------------------------------------------
    # Quality Scores
    # ------------------------------------------------------------------

    async def save_quality_score(self, score: dict[str, Any]) -> int:
        """Insert a quality score record and return its id."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                INSERT INTO quality_scores
                    (result_id, method, score, ci_lower, ci_upper,
                     expected, actual, contamination_risk,
                     judge_model, judge_response)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    score.get("result_id"),
                    score.get("method", ""),
                    score.get("score", 0.0),
                    score.get("ci_lower"),
                    score.get("ci_upper"),
                    score.get("expected", ""),
                    score.get("actual", ""),
                    score.get("contamination_risk", ""),
                    score.get("judge_model", ""),
                    score.get("judge_response", ""),
                ),
            )
            await conn.commit()
            return cursor.lastrowid or 0
        finally:
            await conn.close()

    async def get_scores_for_run(self, run_id: int) -> list[dict[str, Any]]:
        """Fetch all quality scores for a run (via benchmark_results join)."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                """
                SELECT qs.*, br.prompt_id, br.category
                FROM quality_scores qs
                JOIN benchmark_results br ON qs.result_id = br.id
                WHERE br.run_id = ?
                ORDER BY qs.id
                """,
                (run_id,),
            )
            rows = await cursor.fetchall()
            return self._rows_to_list(rows)
        finally:
            await conn.close()

    # ------------------------------------------------------------------
    # Run Scores (aggregated category/overall scores)
    # ------------------------------------------------------------------

    async def save_run_scores(self, run_id: int, scores: dict[str, Any]) -> None:
        """Insert or update aggregated run scores.

        ``scores`` should contain keys like:
            category, score, ci_lower, ci_upper, pass_rate,
            sample_count, coverage, performance_score, overall_score
        """
        conn = await self._connect()
        try:
            # Delete existing scores for this run/category to allow re-computation
            category = scores.get("category", "overall")
            await conn.execute(
                "DELETE FROM run_scores WHERE run_id = ? AND category = ?",
                (run_id, category),
            )

            await conn.execute(
                """
                INSERT INTO run_scores
                    (run_id, category, score, ci_lower, ci_upper,
                     pass_rate, sample_count, coverage,
                     performance_score, overall_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    category,
                    scores.get("score", 0.0),
                    scores.get("ci_lower"),
                    scores.get("ci_upper"),
                    scores.get("pass_rate", 0.0),
                    scores.get("sample_count", 0),
                    scores.get("coverage", 0.0),
                    scores.get("performance_score"),
                    scores.get("overall_score"),
                ),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def get_run_scores(self, run_id: int) -> list[dict[str, Any]]:
        """Fetch aggregated run scores."""
        conn = await self._connect()
        try:
            cursor = await conn.execute(
                "SELECT * FROM run_scores WHERE run_id = ? ORDER BY id",
                (run_id,),
            )
            rows = await cursor.fetchall()
            return self._rows_to_list(rows)
        finally:
            await conn.close()

    # ------------------------------------------------------------------
    # Export / Import
    # ------------------------------------------------------------------

    async def export_run(self, run_id: int) -> dict[str, Any]:
        """Full export of a run including all results and scores."""
        run = await self.get_run(run_id)
        if run is None:
            return {"error": f"Run {run_id} not found"}

        results = await self.get_results_for_run(run_id)

        # Fetch quality scores for each result
        conn = await self._connect()
        try:
            for result in results:
                cursor = await conn.execute(
                    "SELECT * FROM quality_scores WHERE result_id = ?",
                    (result["id"],),
                )
                rows = await cursor.fetchall()
                result["quality_scores"] = self._rows_to_list(rows)
        finally:
            await conn.close()

        run_scores = await self.get_run_scores(run_id)

        return {
            "format_version": 1,
            "exported_at": datetime.now(UTC).isoformat(),
            "run": run,
            "results": results,
            "run_scores": run_scores,
        }

    async def import_run(self, data: dict[str, Any]) -> int:
        """Import a run from exported data and return the new run id.

        The imported run's status is set to "imported" to distinguish it
        from locally-generated runs.
        """
        run_data = data.get("run", {})
        run_data["status"] = "imported"

        # Serialize config back to JSON string if it's a dict
        if isinstance(run_data.get("config"), dict):
            run_data["config"] = json.dumps(run_data["config"])

        conn = await self._connect()
        try:
            # Insert the run
            cursor = await conn.execute(
                """
                INSERT INTO benchmark_runs
                    (model, model_digest, suite, config, status,
                     created_at, started_at, completed_at, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_data.get("model", ""),
                    run_data.get("model_digest", ""),
                    run_data.get("suite", ""),
                    run_data.get("config", "{}"),
                    "imported",
                    run_data.get("created_at", datetime.now(UTC).isoformat()),
                    run_data.get("started_at"),
                    run_data.get("completed_at"),
                    run_data.get("error"),
                ),
            )
            new_run_id = cursor.lastrowid or 0
            await conn.commit()

            # Import results
            for result in data.get("results", []):
                cursor = await conn.execute(
                    """
                    INSERT INTO benchmark_results
                        (run_id, prompt_id, prompt_text, category, response,
                         eval_count, eval_duration, prompt_eval_count,
                         prompt_eval_duration, load_duration, total_duration,
                         tokens_per_sec, ttft, system_snapshot,
                         timeout_flag, refusal_flag)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_run_id,
                        result.get("prompt_id", ""),
                        result.get("prompt_text", ""),
                        result.get("category", ""),
                        result.get("response", ""),
                        result.get("eval_count", 0),
                        result.get("eval_duration", 0),
                        result.get("prompt_eval_count", 0),
                        result.get("prompt_eval_duration", 0),
                        result.get("load_duration", 0),
                        result.get("total_duration", 0),
                        result.get("tokens_per_sec", 0.0),
                        result.get("ttft", 0.0),
                        json.dumps(result.get("system_snapshot", {}))
                        if isinstance(result.get("system_snapshot"), dict)
                        else result.get("system_snapshot", "{}"),
                        1 if result.get("timeout_flag") else 0,
                        1 if result.get("refusal_flag") else 0,
                    ),
                )
                new_result_id = cursor.lastrowid or 0
                await conn.commit()

                # Import quality scores for this result
                for qs in result.get("quality_scores", []):
                    await conn.execute(
                        """
                        INSERT INTO quality_scores
                            (result_id, method, score, ci_lower, ci_upper,
                             expected, actual, contamination_risk,
                             judge_model, judge_response)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_result_id,
                            qs.get("method", ""),
                            qs.get("score", 0.0),
                            qs.get("ci_lower"),
                            qs.get("ci_upper"),
                            qs.get("expected", ""),
                            qs.get("actual", ""),
                            qs.get("contamination_risk", ""),
                            qs.get("judge_model", ""),
                            qs.get("judge_response", ""),
                        ),
                    )
                await conn.commit()

            # Import run scores
            for rs in data.get("run_scores", []):
                await conn.execute(
                    """
                    INSERT INTO run_scores
                        (run_id, category, score, ci_lower, ci_upper,
                         pass_rate, sample_count, coverage,
                         performance_score, overall_score)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_run_id,
                        rs.get("category", ""),
                        rs.get("score", 0.0),
                        rs.get("ci_lower"),
                        rs.get("ci_upper"),
                        rs.get("pass_rate", 0.0),
                        rs.get("sample_count", 0),
                        rs.get("coverage", 0.0),
                        rs.get("performance_score"),
                        rs.get("overall_score"),
                    ),
                )
            await conn.commit()

            logger.info(
                "Imported run %d (original model: %s) with %d results",
                new_run_id,
                run_data.get("model", "unknown"),
                len(data.get("results", [])),
            )
            return new_run_id
        finally:
            await conn.close()
