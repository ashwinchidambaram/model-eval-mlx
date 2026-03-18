"""Tests for the ResultsService (database CRUD operations)."""

import json

import pytest

from mlx_model_eval.services.results_service import ResultsService


# ======================================================================
# Benchmark Runs CRUD
# ======================================================================


class TestBenchmarkRuns:
    async def test_save_and_get_run(self, results_service):
        run_id = await results_service.save_run(
            {
                "model": "test-model:7b",
                "model_digest": "abc123",
                "suite": "quick",
                "config": {"max_tokens": 256},
                "status": "pending",
            }
        )
        assert run_id > 0

        run = await results_service.get_run(run_id)
        assert run is not None
        assert run["model"] == "test-model:7b"
        assert run["suite"] == "quick"
        assert run["status"] == "pending"
        assert isinstance(run["config"], dict)

    async def test_get_nonexistent_run(self, results_service):
        run = await results_service.get_run(99999)
        assert run is None

    async def test_update_run_status(self, results_service):
        run_id = await results_service.save_run(
            {
                "model": "test-model:7b",
                "suite": "quick",
                "status": "pending",
            }
        )

        await results_service.update_run_status(run_id, "running")
        run = await results_service.get_run(run_id)
        assert run["status"] == "running"
        assert run["started_at"] is not None  # auto-set

    async def test_update_run_completed(self, results_service):
        run_id = await results_service.save_run(
            {
                "model": "test-model:7b",
                "suite": "quick",
                "status": "pending",
            }
        )

        await results_service.update_run_status(run_id, "completed")
        run = await results_service.get_run(run_id)
        assert run["status"] == "completed"
        assert run["completed_at"] is not None

    async def test_update_run_with_extra_fields(self, results_service):
        run_id = await results_service.save_run(
            {
                "model": "test-model:7b",
                "suite": "quick",
                "status": "pending",
            }
        )

        await results_service.update_run_status(
            run_id, "running", current_prompt_index=5
        )
        run = await results_service.get_run(run_id)
        assert run["current_prompt_index"] == 5

    async def test_get_runs_pagination(self, results_service):
        for i in range(5):
            await results_service.save_run(
                {
                    "model": f"model-{i}",
                    "suite": "quick",
                    "status": "completed",
                }
            )

        runs = await results_service.get_runs(limit=3, offset=0)
        assert len(runs) == 3

        runs_page2 = await results_service.get_runs(limit=3, offset=3)
        assert len(runs_page2) == 2

    async def test_get_runs_for_model(self, results_service):
        await results_service.save_run(
            {"model": "model-a", "suite": "quick", "status": "completed"}
        )
        await results_service.save_run(
            {"model": "model-b", "suite": "quick", "status": "completed"}
        )
        await results_service.save_run(
            {"model": "model-a", "suite": "standard", "status": "completed"}
        )

        runs = await results_service.get_runs_for_model("model-a")
        assert len(runs) == 2
        assert all(r["model"] == "model-a" for r in runs)

    async def test_delete_run(self, results_service):
        run_id = await results_service.save_run(
            {"model": "test-model", "suite": "quick", "status": "pending"}
        )
        assert await results_service.get_run(run_id) is not None

        await results_service.delete_run(run_id)
        assert await results_service.get_run(run_id) is None


# ======================================================================
# Benchmark Results CRUD
# ======================================================================


class TestBenchmarkResults:
    async def test_save_and_get_results(self, results_service):
        run_id = await results_service.save_run(
            {"model": "test-model", "suite": "quick", "status": "running"}
        )

        result_id = await results_service.save_result(
            {
                "run_id": run_id,
                "prompt_id": "test_01",
                "prompt_text": "What is 2+2?",
                "category": "reasoning",
                "response": "4",
                "eval_count": 10,
                "eval_duration": 500_000_000,
                "prompt_eval_count": 5,
                "prompt_eval_duration": 200_000_000,
                "load_duration": 100_000_000,
                "total_duration": 800_000_000,
                "tokens_per_sec": 20.0,
                "ttft": 0.2,
                "system_snapshot": {"cpu_percent": 50.0},
            }
        )
        assert result_id > 0

        results = await results_service.get_results_for_run(run_id)
        assert len(results) == 1
        assert results[0]["prompt_id"] == "test_01"
        assert results[0]["response"] == "4"
        assert results[0]["tokens_per_sec"] == 20.0
        assert isinstance(results[0]["system_snapshot"], dict)

    async def test_multiple_results(self, results_service):
        run_id = await results_service.save_run(
            {"model": "test-model", "suite": "quick", "status": "running"}
        )

        for i in range(5):
            await results_service.save_result(
                {
                    "run_id": run_id,
                    "prompt_id": f"test_{i:02d}",
                    "prompt_text": f"Question {i}",
                    "category": "reasoning",
                    "response": f"Answer {i}",
                }
            )

        results = await results_service.get_results_for_run(run_id)
        assert len(results) == 5

    async def test_cascade_delete(self, results_service):
        run_id = await results_service.save_run(
            {"model": "test-model", "suite": "quick", "status": "running"}
        )
        await results_service.save_result(
            {
                "run_id": run_id,
                "prompt_id": "test_01",
                "response": "answer",
                "category": "reasoning",
            }
        )

        # Delete run should cascade to results
        await results_service.delete_run(run_id)
        results = await results_service.get_results_for_run(run_id)
        assert len(results) == 0


# ======================================================================
# Quality Scores CRUD
# ======================================================================


class TestQualityScores:
    async def test_save_and_get_scores(self, results_service):
        run_id = await results_service.save_run(
            {"model": "test-model", "suite": "quick", "status": "running"}
        )
        result_id = await results_service.save_result(
            {
                "run_id": run_id,
                "prompt_id": "test_01",
                "response": "4",
                "category": "reasoning",
            }
        )

        score_id = await results_service.save_quality_score(
            {
                "result_id": result_id,
                "method": "exact_match_ci",
                "score": 1.0,
                "expected": "4",
                "actual": "4",
                "contamination_risk": "low",
            }
        )
        assert score_id > 0

        scores = await results_service.get_scores_for_run(run_id)
        assert len(scores) == 1
        assert scores[0]["method"] == "exact_match_ci"
        assert scores[0]["score"] == 1.0
        assert scores[0]["prompt_id"] == "test_01"


# ======================================================================
# Run Scores (aggregated)
# ======================================================================


class TestRunScores:
    async def test_save_and_get_run_scores(self, results_service):
        run_id = await results_service.save_run(
            {"model": "test-model", "suite": "quick", "status": "completed"}
        )

        await results_service.save_run_scores(
            run_id,
            {
                "category": "reasoning",
                "score": 0.85,
                "pass_rate": 0.90,
                "sample_count": 10,
                "coverage": 1.0,
                "performance_score": 0.75,
                "overall_score": 0.81,
            },
        )

        scores = await results_service.get_run_scores(run_id)
        assert len(scores) == 1
        assert scores[0]["category"] == "reasoning"
        assert scores[0]["score"] == 0.85

    async def test_overwrite_run_scores(self, results_service):
        run_id = await results_service.save_run(
            {"model": "test-model", "suite": "quick", "status": "completed"}
        )

        # Save initial score
        await results_service.save_run_scores(
            run_id, {"category": "reasoning", "score": 0.80}
        )

        # Overwrite with new score
        await results_service.save_run_scores(
            run_id, {"category": "reasoning", "score": 0.90}
        )

        scores = await results_service.get_run_scores(run_id)
        reasoning_scores = [s for s in scores if s["category"] == "reasoning"]
        assert len(reasoning_scores) == 1
        assert reasoning_scores[0]["score"] == 0.90


# ======================================================================
# Export / Import
# ======================================================================


class TestExportImport:
    async def test_export_run(self, results_service):
        run_id = await results_service.save_run(
            {"model": "test-model", "suite": "quick", "status": "completed"}
        )
        result_id = await results_service.save_result(
            {
                "run_id": run_id,
                "prompt_id": "test_01",
                "response": "4",
                "category": "reasoning",
            }
        )
        await results_service.save_quality_score(
            {
                "result_id": result_id,
                "method": "exact_match_ci",
                "score": 1.0,
            }
        )

        export = await results_service.export_run(run_id)
        assert export["format_version"] == 1
        assert export["run"]["model"] == "test-model"
        assert len(export["results"]) == 1
        assert len(export["results"][0]["quality_scores"]) == 1

    async def test_export_nonexistent(self, results_service):
        export = await results_service.export_run(99999)
        assert "error" in export

    async def test_import_run(self, results_service):
        # First create and export a run
        run_id = await results_service.save_run(
            {"model": "exported-model", "suite": "quick", "status": "completed"}
        )
        result_id = await results_service.save_result(
            {
                "run_id": run_id,
                "prompt_id": "test_01",
                "response": "hello",
                "category": "reasoning",
            }
        )
        await results_service.save_quality_score(
            {
                "result_id": result_id,
                "method": "exact_match_ci",
                "score": 0.9,
            }
        )
        export = await results_service.export_run(run_id)

        # Import it
        new_run_id = await results_service.import_run(export)
        assert new_run_id > 0
        assert new_run_id != run_id

        # Verify imported data
        imported_run = await results_service.get_run(new_run_id)
        assert imported_run["model"] == "exported-model"
        assert imported_run["status"] == "imported"

        imported_results = await results_service.get_results_for_run(new_run_id)
        assert len(imported_results) == 1
        assert imported_results[0]["prompt_id"] == "test_01"
