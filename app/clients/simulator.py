"""Every simulator (A) call the learning service makes. Bodies from dsd_contracts.api."""
import httpx

from dsd_contracts import DayContext
from dsd_contracts import api as A

from ..settings import settings

TIMEOUT = httpx.Timeout(30.0)


async def replay(sim_day: int, from_hours: dict[str, int | None], arm: float) -> dict[str, float]:
    """POST /replay with every batch at one arm, each from its own hour (D45; None: from opening) -> {batch_id: recovery}."""
    req = A.ReplayRequest(sim_day=sim_day, actions=[A.ReplayAction(batch_id=b, discount=arm, from_hour=h)
                                                    for b, h in from_hours.items()])
    async with httpx.AsyncClient(base_url=settings.simulator_url, timeout=TIMEOUT) as c:
        r = await c.post("/replay", json=req.model_dump(mode="json"))
        r.raise_for_status()
        return {b.batch_id: b.recovery for b in A.ReplayResponse.model_validate(r.json()).batches}


async def day_context(sim_day: int) -> DayContext | None:
    try:
        async with httpx.AsyncClient(base_url=settings.simulator_url, timeout=TIMEOUT) as c:
            r = await c.get(f"/day/{sim_day}/context")
            r.raise_for_status()
            return DayContext.model_validate(r.json())
    except (httpx.HTTPError, ValueError):
        return None
