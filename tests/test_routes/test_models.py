"""Tests for model API routes with mocked Ollama."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from mlx_model_eval.config import Settings


@pytest.fixture
def test_settings(tmp_path):
    return Settings(db_path=tmp_path / "test_models.db")


def _make_models_app(test_settings):
    """Build a minimal FastAPI app with the models router mounted
    and app.state.settings set, bypassing the full lifespan."""
    app = FastAPI()
    app.state.settings = test_settings

    from mlx_model_eval.routes.models import router

    app.include_router(router)
    return app


class TestListModels:
    async def test_list_models(self, test_settings):
        mock_response = {
            "models": [
                {
                    "name": "llama3:8b",
                    "digest": "abc123def456",
                    "size": 4_500_000_000,
                    "details": {
                        "parameter_size": "8B",
                        "quantization_level": "Q4_K_M",
                        "family": "llama",
                        "families": ["llama"],
                    },
                    "modified_at": "2024-06-01T00:00:00Z",
                },
                {
                    "name": "qwen2:7b",
                    "digest": "def789abc012",
                    "size": 3_800_000_000,
                    "details": {
                        "parameter_size": "7B",
                        "quantization_level": "Q4_0",
                        "family": "qwen",
                        "families": ["qwen"],
                    },
                    "modified_at": "2024-05-01T00:00:00Z",
                },
            ]
        }

        with patch("mlx_model_eval.routes.models.AsyncClient") as MockClass:
            instance = AsyncMock()
            instance.list.return_value = mock_response
            MockClass.return_value = instance

            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models")
                assert response.status_code == 200
                data = response.json()
                assert "models" in data
                assert data["count"] == 2
                assert data["models"][0]["name"] == "llama3:8b"

    async def test_list_models_empty(self, test_settings):
        with patch("mlx_model_eval.routes.models.AsyncClient") as MockClass:
            instance = AsyncMock()
            instance.list.return_value = {"models": []}
            MockClass.return_value = instance

            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models")
                assert response.status_code == 200
                assert response.json()["count"] == 0

    async def test_list_models_ollama_error(self, test_settings):
        with patch("mlx_model_eval.routes.models.AsyncClient") as MockClass:
            instance = AsyncMock()
            instance.list.side_effect = Exception("Connection refused")
            MockClass.return_value = instance

            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models")
                assert response.status_code == 200
                assert response.json()["count"] == 0


class TestModelSuggestions:
    async def test_model_suggestions(self, test_settings):
        with patch(
            "mlx_model_eval.routes.models._get_available_memory",
            new_callable=AsyncMock,
            return_value=16 * 1024**3,
        ):
            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models/suggestions")
                assert response.status_code == 200
                data = response.json()
                assert "suggestions" in data
                assert "general" in data["suggestions"]
                assert "coding" in data["suggestions"]
                assert "vision" in data["suggestions"]
                assert "small" in data["suggestions"]

    async def test_suggestions_filter_by_memory(self, test_settings):
        with patch(
            "mlx_model_eval.routes.models._get_available_memory",
            new_callable=AsyncMock,
            return_value=2 * 1024**3,  # Only 2 GB
        ):
            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models/suggestions")
                data = response.json()
                # Models requiring 8+ GB should be marked unavailable
                general = data["suggestions"]["general"]
                for model in general:
                    if model["min_memory_gb"] > 2:
                        assert model["available"] is False


class TestModelInfo:
    async def test_model_info(self, test_settings):
        mock_show_response = {
            "details": {
                "parameter_size": "8B",
                "family": "llama",
                "families": ["llama"],
                "format": "gguf",
            },
            "model_info": {"general.context_length": 8192},
            "template": "{{ .Prompt }}",
            "system": "",
        }
        with patch("mlx_model_eval.routes.models.AsyncClient") as MockClass:
            instance = AsyncMock()
            instance.show.return_value = mock_show_response
            MockClass.return_value = instance

            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models/llama3:8b/info")
                assert response.status_code == 200
                data = response.json()
                assert data["name"] == "llama3:8b"
                assert "completion" in data["capabilities"]
                assert data["num_ctx"] == 8192

    async def test_model_info_with_vision(self, test_settings):
        mock_show_response = {
            "details": {
                "parameter_size": "11B",
                "family": "llama",
                "families": ["llama", "clip"],
                "format": "gguf",
            },
            "model_info": {"general.context_length": 4096},
            "template": "{{ .Prompt }}",
            "system": "",
        }
        with patch("mlx_model_eval.routes.models.AsyncClient") as MockClass:
            instance = AsyncMock()
            instance.show.return_value = mock_show_response
            MockClass.return_value = instance

            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models/llava:11b/info")
                assert response.status_code == 200
                data = response.json()
                assert "vision" in data["capabilities"]
                assert data["has_vision"] is True

    async def test_model_info_with_tools(self, test_settings):
        mock_show_response = {
            "details": {
                "parameter_size": "8B",
                "family": "llama",
                "families": ["llama"],
                "format": "gguf",
            },
            "model_info": {"general.context_length": 4096},
            "template": "<|tool_call|>{{ .ToolCall }}",
            "system": "",
        }
        with patch("mlx_model_eval.routes.models.AsyncClient") as MockClass:
            instance = AsyncMock()
            instance.show.return_value = mock_show_response
            MockClass.return_value = instance

            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models/tool-model:8b/info")
                assert response.status_code == 200
                data = response.json()
                assert "tools" in data["capabilities"]
                assert data["has_tools"] is True

    async def test_model_info_not_found(self, test_settings):
        with patch("mlx_model_eval.routes.models.AsyncClient") as MockClass:
            instance = AsyncMock()
            instance.show.side_effect = Exception("Model not found")
            MockClass.return_value = instance

            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models/nonexistent/info")
                assert response.status_code == 404
