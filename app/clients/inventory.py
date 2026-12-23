"""Inventory (A) calls."""
import httpx

from dsd_contracts import api as A

from ..settings import settings


async def batch(batch_id: str) -> A.BatchRecord | None:
    try:
        async with httpx.AsyncClient(base_url=settings.inventory_url, timeout=httpx.Timeout(30.0)) as c:
            r = await c.get(f"/batches/{batch_id}")
            r.raise_for_status()
            return A.BatchRecord.model_validate(r.json())
    except (httpx.HTTPError, ValueError):
        return None
