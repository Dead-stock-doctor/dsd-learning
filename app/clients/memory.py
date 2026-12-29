"""memory-service (C) calls. Public bodies from dsd_contracts.api; /lessons/nearest and /evidence are C-internal."""
import logging

import httpx

from dsd_contracts import Beta
from dsd_contracts import api as A

from ..settings import settings

log = logging.getLogger(__name__)


def _c() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=settings.memory_url, timeout=httpx.Timeout(30.0))


async def lessons(category: str) -> list[A.LessonView]:
    async with _c() as c:
        r = await c.get("/lessons")
        r.raise_for_status()
        return [lv for lv in map(A.LessonView.model_validate, r.json())
                if lv.status != "retired" and lv.category in (category, None)]


async def all_lessons() -> list[A.LessonView]:
    """Every lesson, retired ones too (post-mortems name what a night wrote, whatever became of it)."""
    async with _c() as c:
        r = await c.get("/lessons")
        r.raise_for_status()
        return [A.LessonView.model_validate(x) for x in r.json()]


async def nearest(embedding: list[float], category: str | None, k: int = 20) -> list[dict]:
    async with _c() as c:
        r = await c.post("/lessons/nearest", json={"embedding": embedding, "k": k, "category": category})
        r.raise_for_status()
        return r.json()


async def create_lesson(body: A.LessonCreate, embedding: list[float]) -> A.LessonView:
    async with _c() as c:
        r = await c.post("/lessons", json={**body.model_dump(mode="json"), "embedding": embedding})
        r.raise_for_status()
        return A.LessonView.model_validate(r.json())


async def add_evidence(lesson_id: str, evidence: str, corroborated: bool = False) -> None:
    async with _c() as c:
        body = {"evidence": evidence, "corroborated": corroborated}
        (await c.post(f"/lessons/{lesson_id}/evidence", json=body)).raise_for_status()


async def feedback(lesson_id: str, success: bool) -> bool:
    async with _c() as c:
        r = await c.post(f"/lessons/{lesson_id}/feedback", json=A.FeedbackIn(success=success).model_dump())
        if r.status_code == 404:
            log.warning(f"feedback for unknown lesson {lesson_id}")
            return False
        r.raise_for_status()
        return True


async def get_posteriors(keys: list[str]) -> dict[str, Beta]:
    if not keys:
        return {}
    async with _c() as c:
        r = await c.get("/posteriors", params=[("keys", k) for k in keys])
        r.raise_for_status()
        return {k: Beta.model_validate(v) for k, v in r.json().items()}


async def put_posteriors(posteriors: dict[str, Beta]) -> None:
    if not posteriors:
        return
    async with _c() as c:
        r = await c.put("/posteriors", json={k: v.model_dump() for k, v in posteriors.items()})
        r.raise_for_status()
