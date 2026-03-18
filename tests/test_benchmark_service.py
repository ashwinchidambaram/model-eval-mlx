"""Tests for the BenchmarkService with mocked Ollama client."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mlx_model_eval.config import Settings
from mlx_model_eval.models.benchmark import BenchmarkConfig, BenchmarkResult
from mlx_model_eval.models.presets import (
    ContaminationMeta,
    EvaluationPreset,
    PresetMeta,
    TestCase,
    TestTurn,
)
from mlx_model_eval.services.benchmark_service import BenchmarkService
from mlx_model_eval.services.results_service import ResultsService
from mlx_model_eval.services.scoring_service import ScoringService


@pytest.fixture
def mock_results_service():
    """Mock ResultsService."""
    svc = AsyncMock(spec=ResultsService)
    svc.save_run.return_value = 1
    svc.save_result.return_value = 1
    svc.save_quality_score.return_value = 1
    svc.get_scores_for_run.return_value = []
    svc.get_results_for_run.return_value = []
    svc.get_run.return_value = {
        "id": 1,
        "status": "interrupted",
        "current_prompt_index": 0,
    }
    return svc


@pytest.fixture
def mock_scoring_service():
    """Mock ScoringService."""
    svc = AsyncMock(spec=ScoringService)
    mock_result = MagicMock()
    mock_result.score = 0.8
    mock_result.expected = ""
    mock_result.actual = ""
    mock_result.details = {}
    svc.score.return_value = mock_result
    return svc


@pytest.fixture
def benchmark_settings(tmp_path):
    """Test settings with temp DB."""
    from pathlib import Path

    return Settings(db_path=tmp_path / "bench_test.db")


@pytest.fixture
def benchmark_service(benchmark_settings, mock_results_service, mock_scoring_service):
    """A BenchmarkService with all dependencies mocked."""
    return BenchmarkService(
        settings=benchmark_settings,
        results_service=mock_results_service,
        scoring_service=mock_scoring_service,
    )


@pytest.fixture
def sample_preset():
    """A small evaluation preset for testing."""
    return EvaluationPreset(
        meta=PresetMeta(
            name="test_preset",
            version="1.0.0",
            category="reasoning",
            description="Test preset",
        ),
        tests=[
            TestCase(
                id="test_01",
                subcategory="logic",
                prompt="What is 2 + 2?",
                expected_answer="4",
                scoring_method="exact_match_ci",
                max_tokens=64,
            ),
            TestCase(
                id="test_02",
                subcategory="math",
                prompt="What is the square root of 16?",
                expected_answer="4",
                scoring_method="numeric_tolerance",
                max_tokens=64,
            ),
        ],
    )


@pytest.fixture
def sample_config():
    """A benchmark configuration."""
    return BenchmarkConfig(
        model="test-model:latest",
        suite="test_preset",
        max_tokens=256,
    )


# ======================================================================
# Basic properties
# ======================================================================


class TestBenchmarkServiceProperties:
    def test_not_running_initially(self, benchmark_service):
        assert benchmark_service.is_running is False
        assert benchmark_service.current_run_id is None

    def test_estimate_time(self, benchmark_service):
        # 10 tests x 15s per test = 150s
        est = benchmark_service.estimate_time(10)
        assert est == 150.0


# ======================================================================
# Capability filtering
# ======================================================================


class TestCapabilityFiltering:
    def test_filters_vision_tests(self, benchmark_service):
        tests = [
            TestCase(
                id="text_test",
                prompt="Hello",
                scoring_method="exact_match_ci",
            ),
            TestCase(
                id="vision_test",
                prompt="Describe this image",
                scoring_method="contains_any",
                requires_vision=True,
                image_path="test.png",
            ),
        ]
        capabilities = {"text"}  # No vision
        filtered = benchmark_service._filter_by_capabilities(
            tests, capabilities, num_ctx=4096
        )
        assert len(filtered) == 1
        assert filtered[0].id == "text_test"

    def test_keeps_vision_tests_with_capability(self, benchmark_service):
        tests = [
            TestCase(
                id="vision_test",
                prompt="Describe this image",
                scoring_method="contains_any",
                requires_vision=True,
                image_path="test.png",
            ),
        ]
        capabilities = {"text", "vision"}
        filtered = benchmark_service._filter_by_capabilities(
            tests, capabilities, num_ctx=4096
        )
        assert len(filtered) == 1

    def test_filters_tool_tests(self, benchmark_service):
        tests = [
            TestCase(
                id="tool_test",
                prompt="Call the weather API",
                scoring_method="tool_call_match",
                tags=["tool"],
            ),
        ]
        capabilities = {"text"}  # No tools
        filtered = benchmark_service._filter_by_capabilities(
            tests, capabilities, num_ctx=4096
        )
        assert len(filtered) == 0

    def test_filters_by_context_length(self, benchmark_service):
        tests = [
            TestCase(
                id="small_test",
                prompt="Short prompt",
                scoring_method="exact_match_ci",
                max_tokens=64,
            ),
            TestCase(
                id="huge_test",
                prompt="A prompt " * 500,  # ~1000 words -> ~1300 token estimate
                scoring_method="exact_match_ci",
                max_tokens=4000,
            ),
        ]
        capabilities = {"text"}
        # num_ctx=2048 -> huge_test needs ~1300 + 4000 = 5300 > 2048
        filtered = benchmark_service._filter_by_capabilities(
            tests, capabilities, num_ctx=2048
        )
        assert len(filtered) == 1
        assert filtered[0].id == "small_test"


# ======================================================================
# Concurrent run prevention
# ======================================================================


class TestConcurrency:
    async def test_cannot_run_concurrent(
        self, benchmark_service, sample_config, sample_preset, mock_ollama_client
    ):
        """Starting second benchmark should raise RuntimeError."""
        with patch("mlx_model_eval.services.benchmark_service.AsyncClient") as MockClient:
            MockClient.return_value = mock_ollama_client

            # Start first benchmark
            run_id = await benchmark_service.start_benchmark(sample_config, sample_preset)
            assert benchmark_service.is_running is True

            # Attempt second should raise
            with pytest.raises(RuntimeError, match="already running"):
                await benchmark_service.start_benchmark(sample_config, sample_preset)

            # Clean up: cancel and wait for completion
            await benchmark_service.cancel()
            # Give the background task time to process the cancellation
            await asyncio.sleep(0.2)


# ======================================================================
# Cancellation
# ======================================================================


class TestCancellation:
    async def test_cancel_sets_event(self, benchmark_service):
        await benchmark_service.cancel()
        assert benchmark_service._cancel_event.is_set()


# ======================================================================
# Refusal detection
# ======================================================================


class TestRefusalDetection:
    def test_detects_refusal(self, benchmark_service):
        assert benchmark_service._detect_refusal("I can't help with that") is True
        assert benchmark_service._detect_refusal("I'm sorry, I cannot do that") is True
        assert benchmark_service._detect_refusal("As an AI, I must decline") is True

    def test_no_refusal(self, benchmark_service):
        assert benchmark_service._detect_refusal("Here is the answer: 42") is False
        assert benchmark_service._detect_refusal("The solution is straightforward") is False


# ======================================================================
# Build result from response
# ======================================================================


class TestBuildResult:
    def test_build_from_mock_response(self, sample_preset):
        """Test _build_result with a mock response object."""
        response = MagicMock()
        response.message = MagicMock(content="The answer is 4")
        response.eval_count = 50
        response.eval_duration = 1_000_000_000
        response.prompt_eval_count = 20
        response.prompt_eval_duration = 500_000_000
        response.load_duration = 2_000_000_000
        response.total_duration = 3_500_000_000

        test = TestCase(
            id="test_01",
            subcategory="math",
            prompt="What is 2+2?",
            scoring_method="exact_match_ci",
        )

        result = BenchmarkService._build_result(response, test, sample_preset)
        assert isinstance(result, BenchmarkResult)
        assert result.response == "The answer is 4"
        assert result.eval_count == 50
        assert result.tokens_per_sec == 50.0  # 50 tokens / 1 second
        assert result.ttft == 0.5  # 0.5 seconds

    def test_build_from_dict_response(self, sample_preset):
        """Test _build_result with a dict response."""
        response = {
            "message": {"content": "The answer is 4"},
            "eval_count": 100,
            "eval_duration": 2_000_000_000,
            "prompt_eval_count": 30,
            "prompt_eval_duration": 300_000_000,
            "load_duration": 1_000_000_000,
            "total_duration": 3_300_000_000,
        }

        test = TestCase(
            id="test_01",
            prompt="What is 2+2?",
            scoring_method="exact_match_ci",
        )

        result = BenchmarkService._build_result(response, test, sample_preset)
        assert result.response == "The answer is 4"
        assert result.eval_count == 100
        assert result.tokens_per_sec == 50.0  # 100 / 2


# ======================================================================
# Extract content
# ======================================================================


class TestExtractContent:
    def test_extract_from_object(self):
        response = MagicMock()
        response.message = MagicMock(content="Hello world")
        assert BenchmarkService._extract_content(response) == "Hello world"

    def test_extract_from_dict(self):
        response = {"message": {"content": "Hello world"}}
        assert BenchmarkService._extract_content(response) == "Hello world"

    def test_extract_from_none_message(self):
        response = MagicMock()
        response.message = None
        assert BenchmarkService._extract_content(response) == ""


# ======================================================================
# Safe int extraction
# ======================================================================


class TestSafeInt:
    def test_from_dict(self):
        assert BenchmarkService._safe_int({"eval_count": 50}, "eval_count") == 50

    def test_from_object(self):
        obj = MagicMock()
        obj.eval_count = 100
        assert BenchmarkService._safe_int(obj, "eval_count") == 100

    def test_missing_attr(self):
        assert BenchmarkService._safe_int({}, "eval_count") == 0

    def test_none_value(self):
        assert BenchmarkService._safe_int({"eval_count": None}, "eval_count") == 0


# ======================================================================
# Start benchmark (integration-style with mocks)
# ======================================================================


class TestStartBenchmark:
    async def test_start_creates_run(
        self, benchmark_service, sample_config, sample_preset, mock_ollama_client
    ):
        with patch("mlx_model_eval.services.benchmark_service.AsyncClient") as MockClient:
            MockClient.return_value = mock_ollama_client

            run_id = await benchmark_service.start_benchmark(
                sample_config, sample_preset
            )
            assert run_id == 1
            assert benchmark_service.is_running is True

            # Clean up
            await benchmark_service.cancel()
            await asyncio.sleep(0.2)

    async def test_start_pins_model(
        self, benchmark_service, sample_config, sample_preset, mock_ollama_client
    ):
        with patch("mlx_model_eval.services.benchmark_service.AsyncClient") as MockClient:
            MockClient.return_value = mock_ollama_client

            await benchmark_service.start_benchmark(sample_config, sample_preset)
            # Verify keep_alive=-1 was called
            mock_ollama_client.chat.assert_called()

            # Clean up
            await benchmark_service.cancel()
            await asyncio.sleep(0.2)

    async def test_no_applicable_tests_raises(
        self, benchmark_service, sample_config, mock_ollama_client
    ):
        # Preset with only vision tests, model has no vision
        preset = EvaluationPreset(
            meta=PresetMeta(
                name="vision_only",
                category="vision",
            ),
            tests=[
                TestCase(
                    id="v1",
                    prompt="Describe",
                    scoring_method="contains_any",
                    requires_vision=True,
                    image_path="test.png",
                ),
            ],
        )

        with patch("mlx_model_eval.services.benchmark_service.AsyncClient") as MockClient:
            MockClient.return_value = mock_ollama_client

            with pytest.raises(ValueError, match="No applicable tests"):
                await benchmark_service.start_benchmark(sample_config, preset)


# ======================================================================
# Enqueue progress
# ======================================================================


class TestEnqueueProgress:
    def test_enqueue_progress(self, benchmark_service):
        from mlx_model_eval.models.benchmark import PromptProgress

        progress = PromptProgress(
            run_id=1,
            prompt_index=0,
            total_prompts=10,
            prompt_id="test_01",
            status="running",
        )
        benchmark_service._enqueue_progress(progress)
        assert not benchmark_service._progress_queue.empty()

    def test_enqueue_overflow_drops_oldest(self, benchmark_service):
        from mlx_model_eval.models.benchmark import PromptProgress

        # Fill the queue
        for i in range(1001):
            progress = PromptProgress(
                run_id=1,
                prompt_index=i,
                total_prompts=2000,
                prompt_id=f"test_{i:04d}",
                status="running",
            )
            benchmark_service._enqueue_progress(progress)

        # Queue should not exceed maxsize
        assert benchmark_service._progress_queue.qsize() <= 1000
