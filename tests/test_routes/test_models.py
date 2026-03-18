"""Tests for model API routes with mocked MLX service."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from mlx_model_eval.config import Settings


@pytest.fixture
def test_settings(tmp_path):
    return Settings(db_path=tmp_path / "test_models.db")


def _make_models_app(test_settings, mock_mlx_svc=None):
    """Build a minimal FastAPI app with the models router mounted."""
    app = FastAPI()
    app.state.settings = test_settings

    if mock_mlx_svc is None:
        mock_mlx_svc = AsyncMock()
        mock_mlx_svc.list_models.return_value = []
        mock_mlx_svc.show_model.return_value = {}
        mock_mlx_svc.health_check.return_value = True

    app.state.mlx = mock_mlx_svc

    from mlx_model_eval.routes.models import router
    app.include_router(router)
    return app


class TestListModels:
    async def test_list_models(self, test_settings):
        mock_svc = AsyncMock()
        mock_svc.list_models.return_value = [
            {
                "name": "mlx-community/Llama-3-8B-Instruct-4bit",
                "size": 4_500_000_000,
                "parameter_size": "8B",
                "quantization": "4bit",
                "repo_id": "mlx-community/Llama-3-8B-Instruct-4bit",
            },
            {
                "name": "mlx-community/Qwen2-7B-Instruct-4bit",
                "size": 3_800_000_000,
                "parameter_size": "7B",
                "quantization": "4bit",
                "repo_id": "mlx-community/Qwen2-7B-Instruct-4bit",
            },
        ]

        app = _make_models_app(test_settings, mock_svc)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/models")
            assert response.status_code == 200
            data = response.json()
            assert "models" in data
            assert data["count"] == 2

    async def test_list_models_empty(self, test_settings):
        mock_svc = AsyncMock()
        mock_svc.list_models.return_value = []

        app = _make_models_app(test_settings, mock_svc)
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

    async def test_suggestions_filter_by_memory(self, test_settings):
        with patch(
            "mlx_model_eval.routes.models._get_available_memory",
            new_callable=AsyncMock,
            return_value=2 * 1024**3,
        ):
            app = _make_models_app(test_settings)
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/api/models/suggestions")
                data = response.json()
                general = data["suggestions"]["general"]
                for model in general:
                    if model["min_memory_gb"] > 2:
                        assert model["available"] is False
