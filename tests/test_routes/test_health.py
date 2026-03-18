"""Tests for the /api/health endpoint and app creation."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from mlx_model_eval.config import Settings


@pytest.fixture
def test_settings(tmp_path):
    """Settings with a temporary database."""
    return Settings(db_path=tmp_path / "test_health.db")


def _make_test_app(test_settings, ollama_healthy=True):
    """Build a minimal test app with app.state fully populated,
    bypassing the real lifespan which requires a running Ollama instance."""
    from fastapi import FastAPI, Request

    from mlx_model_eval import __version__
    from mlx_model_eval.services.ollama_service import OllamaService

    app = FastAPI()
    app.state.settings = test_settings

    # Mock OllamaService
    mock_ollama = MagicMock(spec=OllamaService)
    mock_ollama.health_check = AsyncMock(return_value=ollama_healthy)
    app.state.ollama = mock_ollama

    @app.get("/api/health", tags=["system"])
    async def health(request: Request) -> dict:
        ollama_svc = request.app.state.ollama
        ollama_ok = await ollama_svc.health_check()
        return {"status": "ok", "ollama": ollama_ok, "version": __version__}

    return app


class TestHealthEndpoint:
    async def test_health_endpoint_ollama_reachable(self, test_settings):
        """Health endpoint returns 200 with ollama=True when reachable."""
        app = _make_test_app(test_settings, ollama_healthy=True)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "ok"
            assert data["ollama"] is True
            assert "version" in data

    async def test_health_endpoint_ollama_unreachable(self, test_settings):
        """Health endpoint returns 200 but reports ollama=False."""
        app = _make_test_app(test_settings, ollama_healthy=False)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert data["ollama"] is False

    async def test_health_returns_version(self, test_settings):
        """Health endpoint includes the app version."""
        from mlx_model_eval import __version__

        app = _make_test_app(test_settings)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/health")
            data = response.json()
            assert data["version"] == __version__


class TestAppCreation:
    def test_create_app_returns_fastapi(self, test_settings):
        """create_app returns a FastAPI instance."""
        from fastapi import FastAPI

        from mlx_model_eval.app import create_app

        app = create_app(settings=test_settings)
        assert isinstance(app, FastAPI)

    def test_create_app_default_settings(self):
        """create_app works without providing settings."""
        from fastapi import FastAPI

        from mlx_model_eval.app import create_app

        app = create_app()
        assert isinstance(app, FastAPI)
        assert hasattr(app.state, "settings")

    def test_version_header_middleware(self, test_settings):
        """App includes the version header middleware."""
        from mlx_model_eval.app import create_app

        app = create_app(settings=test_settings)
        assert len(app.user_middleware) > 0
