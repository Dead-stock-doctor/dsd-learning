from fastapi.testclient import TestClient

from app.main import app
from app.settings import settings
from dsd_contracts import api as A

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"service": "learning", "status": "ok"}


def test_settings_load():
    assert settings.env == "dev" and settings.log_level


def test_endpoints_return_valid_empty_responses():
    assert client.get("/curve").json() == []
    assert client.post("/mode", json={"learning": False}).json() == {"learning": False}
    assert client.post("/mode", json={"learning": True}).json() == {"learning": True}
    assert A.NightlyResult.model_validate(client.post("/nightly/3").json()).sim_day == 3
