"""storefront (B) call: the B2B agent's offers and what became of them (D72). learning reads them as a viewer."""
import httpx

from ..settings import settings

AS_VIEWER = {"X-User-Id": "service-learning", "X-User-Email": "learning@service.local", "X-User-Role": "viewer"}


async def agent_deals() -> list[dict]:
    """Every offer the agent made, newest first; raises when storefront cannot be read."""
    async with httpx.AsyncClient(base_url=settings.storefront_url, timeout=httpx.Timeout(10.0)) as c:
        r = await c.get("/manage/agent-deals", headers=AS_VIEWER)
        r.raise_for_status()
        return r.json()["offers"]
