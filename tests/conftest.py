import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

SERVICE = Path(__file__).parents[1]


def _db_ok() -> bool:
    import asyncpg

    url = os.environ.get("DATABASE_URL", "").replace("postgresql+asyncpg", "postgresql")
    if not url:
        return False

    async def probe():
        c = await asyncpg.connect(url, timeout=3)
        await c.close()
    try:
        asyncio.run(probe())
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def migrated():
    if not _db_ok():
        pytest.skip("DATABASE_URL not reachable (start the compose db)")
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=SERVICE, check=True)


@pytest.fixture
def client(migrated, monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app, state
    from app.settings import settings
    monkeypatch.setattr(settings, "bus_enabled", False)
    monkeypatch.setattr(settings, "azure_openai_api_key", "")
    monkeypatch.setattr(settings, "storefront_url", "")  # D72: a test that wants the offers brings storefront
    state.learning_on = True
    with TestClient(app) as c:
        assert c.post("/admin/reset").status_code == 200
        yield c
