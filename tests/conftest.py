"""Shared test fixtures for ollama-model-eval."""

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
# Mock Ollama client
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_ollama_client():
    """Mock Ollama AsyncClient with realistic response shapes."""
    client = AsyncMock()

    # Mock list() response
    client.list.return_value = {
        "models": [
            {
                "name": "test-model:latest",
                "digest": "abc123def456",
                "size": 4_000_000_000,
                "details": {
                    "parameter_size": "7B",
                    "quantization_level": "Q4_K_M",
                    "family": "llama",
                    "families": ["llama"],
                },
                "modified_at": "2024-01-01T00:00:00Z",
            },
        ]
    }

    # Mock show() response
    client.show.return_value = {
        "details": {
            "parameter_size": "7B",
            "family": "llama",
            "families": ["llama"],
            "format": "gguf",
        },
        "model_info": {"general.context_length": 4096},
        "template": "{{ .Prompt }}",
        "system": "",
        "capabilities": ["completion"],
    }

    # Mock chat() response
    chat_response = MagicMock()
    chat_response.message = MagicMock(content="Test response")
    chat_response.eval_count = 50
    chat_response.eval_duration = 1_000_000_000  # 1 second in nanoseconds
    chat_response.prompt_eval_count = 20
    chat_response.prompt_eval_duration = 500_000_000
    chat_response.load_duration = 2_000_000_000
    chat_response.total_duration = 3_500_000_000
    client.chat.return_value = chat_response

    return client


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
