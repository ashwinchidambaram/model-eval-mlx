"""Shared test fixtures for mlx-model-eval."""

import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Temporary database
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db(tmp_path):
    """Provide a temporary SQLite database path."""
    return str(tmp_path / "test.db")


@pytest.fixture
async def initialized_db(temp_db):
    """Provide a temporary database with migrations applied."""
    import aiosqlite

    from mlx_model_eval.database import run_migrations

    conn = await aiosqlite.connect(temp_db)
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA foreign_keys = ON")
    try:
        await run_migrations(conn)
        await conn.commit()
        yield temp_db
    finally:
        await conn.close()


# ---------------------------------------------------------------------------
# Mock MLX service
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_mlx_service():
    """Mock MLXService with realistic response shapes."""
    svc = AsyncMock()

    # Mock health_check
    svc.health_check.return_value = True

    # Mock list_models
    svc.list_models.return_value = [
        {
            "name": "mlx-community/test-model-4bit",
            "size": 4_000_000_000,
            "parameter_size": "7B",
            "quantization": "4bit",
            "repo_id": "mlx-community/test-model-4bit",
            "local_path": "/tmp/test-model",
        },
    ]

    # Mock show_model
    svc.show_model.return_value = {
        "name": "mlx-community/test-model-4bit",
        "config": {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "max_position_embeddings": 4096,
        },
        "tokenizer_config": {},
        "chat_template": "",
    }

    # Mock get_model_capabilities
    svc.get_model_capabilities.return_value = {"text"}

    # Mock get_model_digest
    svc.get_model_digest.return_value = "abc123def456"

    # Mock chat response (Ollama-compatible format)
    svc.chat.return_value = {
        "message": {"role": "assistant", "content": "Test response"},
        "eval_count": 50,
        "eval_duration": 1_000_000_000,
        "prompt_eval_count": 20,
        "prompt_eval_duration": 500_000_000,
        "load_duration": 0,
        "total_duration": 1_500_000_000,
    }

    # Mock load/unload
    svc.load_model.return_value = None
    svc.unload_model.return_value = None

    return svc


# ---------------------------------------------------------------------------
# Application settings
# ---------------------------------------------------------------------------


@pytest.fixture
def settings():
    """Test settings with a temporary database."""
    from mlx_model_eval.config import Settings

    return Settings(db_path=Path(tempfile.mktemp(suffix=".db")))


# ---------------------------------------------------------------------------
# Scoring service
# ---------------------------------------------------------------------------


@pytest.fixture
def scorer():
    """A ScoringService instance with no judge configured."""
    from mlx_model_eval.services.scoring_service import ScoringService

    return ScoringService()


# ---------------------------------------------------------------------------
# Statistics service
# ---------------------------------------------------------------------------


@pytest.fixture
def stats():
    """A StatisticsService instance."""
    from mlx_model_eval.services.statistics_service import StatisticsService

    return StatisticsService()


# ---------------------------------------------------------------------------
# Results service
# ---------------------------------------------------------------------------


@pytest.fixture
def results_service(initialized_db):
    """A ResultsService backed by a temporary database with migrations applied."""
    from mlx_model_eval.services.results_service import ResultsService

    return ResultsService(db_path=initialized_db)
