from fastapi.testclient import TestClient

from app.main import app
from app.settings import settings

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"service": "learning", "status": "ok"}


def test_settings_load():
    assert settings.env == "dev" and settings.log_level
