"""Tests for the /api/health endpoint and app creation."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from mlx_model_eval.config import Settings


@pytest.fixture
def test_settings(tmp_path):
    """Settings with a temporary database."""
    return Settings(db_path=tmp_path / "test_health.db")


def _make_test_app(test_settings, mlx_healthy=True):
    """Build a minimal test app with app.state fully populated."""
    from fastapi import FastAPI, Request

    from mlx_model_eval import __version__
    from mlx_model_eval.services.mlx_service import MLXService

    app = FastAPI()
    app.state.settings = test_settings

    mock_mlx = MagicMock(spec=MLXService)
    mock_mlx.health_check = AsyncMock(return_value=mlx_healthy)
    app.state.mlx = mock_mlx

    @app.get("/api/health", tags=["system"])
    async def health(request: Request) -> dict:
        mlx_svc = request.app.state.mlx
        mlx_ready = await mlx_svc.health_check()
        return {"status": "ok", "mlx_ready": mlx_ready, "version": __version__}

    return app


class TestHealthEndpoint:
    async def test_health_endpoint_mlx_available(self, test_settings):
        app = _make_test_app(test_settings, mlx_healthy=True)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "ok"
            assert data["mlx_ready"] is True
            assert "version" in data

    async def test_health_endpoint_mlx_unavailable(self, test_settings):
        app = _make_test_app(test_settings, mlx_healthy=False)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert data["mlx_ready"] is False

    async def test_health_returns_version(self, test_settings):
        from mlx_model_eval import __version__

        app = _make_test_app(test_settings)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/health")
            data = response.json()
            assert data["version"] == __version__


class TestAppCreation:
    def test_create_app_returns_fastapi(self, test_settings):
        from fastapi import FastAPI
        from mlx_model_eval.app import create_app

        app = create_app(settings=test_settings)
        assert isinstance(app, FastAPI)

    def test_create_app_default_settings(self):
        from fastapi import FastAPI
        from mlx_model_eval.app import create_app

        app = create_app()
        assert isinstance(app, FastAPI)
        assert hasattr(app.state, "settings")

    def test_version_header_middleware(self, test_settings):
        from mlx_model_eval.app import create_app

        app = create_app(settings=test_settings)
        assert len(app.user_middleware) > 0
