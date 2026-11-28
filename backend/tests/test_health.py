"""Tests for FastAPI /health endpoint."""

from fastapi.testclient import TestClient
from retinaguard.api.main import app

client = TestClient(app)


def test_health_check_endpoint() -> None:
    """Verify that /health returns 200 OK with expected status, service identity, and model_loaded."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "retinaguard-api"
    assert data["country_context"] == "IN"
    assert isinstance(data["model_loaded"], bool)


def test_health_reports_model_loaded_false_when_unavailable() -> None:
    """Verify that /health reports model_loaded=false when inference engine is unavailable."""
    from unittest.mock import MagicMock, patch

    mock_inf = MagicMock()
    mock_inf.is_available = False
    with patch("retinaguard.api.screen._get_inference", return_value=mock_inf):
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is False


def test_root_endpoint() -> None:
    """Verify that root endpoint returns service metadata."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "version" in data
    assert data["mode"] == "DECISION_SUPPORT_ONLY"

