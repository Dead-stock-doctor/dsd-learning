from fastapi.testclient import TestClient

from app.main import app
from app.settings import settings

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"service": "learning", "status": "ok"}


def test_settings_load():
    assert settings.env == "dev" and settings.log_level


def test_metrics_endpoint(monkeypatch):
    """D61: every service serves Prometheus metrics at /metrics. A fake session, so this test never puts a
    connection from its own event loop into the shared pool (the next database test would pick it up)."""
    from fastapi.testclient import TestClient as _Client

    from app import main

    class Rows:
        def all(self):
            return []

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def scalars(self, _query):
            return Rows()

    monkeypatch.setattr(main, "Session", FakeSession)
    r = _Client(app).get("/metrics")
    assert r.status_code == 200 and "dsd_llm_calls_total" in r.text
