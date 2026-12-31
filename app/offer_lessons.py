"""Lessons from the B2B agent's offers (D72): what each kind of business took, at what discount, and what it ignored.

Each night (learning on), offers whose fate is known (taken, bargained, no deal, ignored) and not yet counted are
grouped by business type and food category. Each group becomes one lesson in category "b2b:<category>": the B2B agent
reads those before it picks tomorrow's offers, and no shelf-price agent ever sees them (the orchestrator asks memory
for a batch's own category only). The same group on a later night adds evidence and puts the lesson on probation, as
the critic's lessons do. Code writes every word and number; no model is asked.
"""
import logging
from collections import defaultdict

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from dsd_contracts import api as A

from .clients import memory, storefront
from .db import OfferSeen, Session
from .embeddings import embed

log = logging.getLogger(__name__)

KNOWN = ("taken", "bargained", "no_deal", "ignored")
KIND = {"cafe": "cafés", "hotel": "hotels", "home": "home kitchens", "grocery": "grocers", "wholesale": "wholesalers"}


def kind(business_type: str) -> str:
    return KIND.get(business_type, f"{business_type} businesses")


def situation(business_type: str, category: str) -> str:
    return f"B2B offer at night: {category} close to its date, offered to one of our {kind(business_type)}"


def drafts(offers: list[dict], sim_day: int) -> list[tuple[A.LessonCreate, list[str]]]:
    """One lesson per (business type, category) from offers whose fate is known, with the offers it counts."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for o in offers:
        if o["outcome"] in KNOWN and o.get("category"):
            groups[(o["business_type"], o["category"])].append(o)
    out = []
    for (business_type, category), rows in sorted(groups.items()):
        count = {k: sum(r["outcome"] == k for r in rows) for k in KNOWN}
        bought = [r for r in rows if r["outcome"] in ("taken", "bargained")]
        who = kind(business_type).capitalize()
        if bought:
            discount = round(sum(r["discount"] for r in bought) / len(bought), 2)
            after = f", {count['bargained']} of them after bargaining" if count["bargained"] else ""
            advice = (f"{who} bought {len(bought)} of {len(rows)} {category} offers at about {discount:.0%} off on "
                      f"average{after}. Open {category} offers to them near {discount:.0%} off.")
            suggested = discount
        else:
            opened = sum(r["discount"] for r in rows) / len(rows)
            advice = (f"{who} bought none of {len(rows)} {category} offers (opened at about {opened:.0%} off). Open "
                      f"lower, or offer them something else.")
            suggested = None
        evidence = (f"Day {sim_day}: {len(rows)} {category} offers to {kind(business_type)}: {count['taken']} taken, "
                    f"{count['bargained']} bargained, {count['no_deal']} no deal, {count['ignored']} ignored.")
        out.append((A.LessonCreate(situation=situation(business_type, category), advice=advice, evidence=evidence,
                                   suggested_discount=suggested, category=f"b2b:{category}"), [r["id"] for r in rows]))
    return out


async def learn(sim_day: int) -> dict:
    """Tonight's lessons from offers. Never raises: the shelf's learning must go on without storefront."""
    try:
        offers = await storefront.agent_deals()
    except Exception as e:
        log.warning(f"offer lessons: storefront unavailable ({type(e).__name__})")
        return {"offers": 0, "error": type(e).__name__}
    async with Session() as s:
        seen = set(await s.scalars(select(OfferSeen.deal_id)))
    fresh = [o for o in offers if o["outcome"] in KNOWN and o["id"] not in seen]
    created, merged = [], []
    for body, deal_ids in drafts(fresh, sim_day):
        try:
            existing = next((lv for lv in await memory.lessons(body.category)
                             if lv.category == body.category and lv.situation == body.situation), None)
            if existing:
                await memory.add_evidence(existing.lesson_id, f"{body.evidence} {body.advice}", corroborated=True)
                merged.append(existing.lesson_id)
            else:
                created.append((await memory.create_lesson(body, await embed(body.situation))).lesson_id)
        except Exception as e:  # not marked as counted, so a later night tries these offers again
            log.warning(f"offer lessons: could not write the {body.category} lesson ({type(e).__name__})")
            continue
        try:
            async with Session() as s:  # counted once the lesson holds them
                s.add_all(OfferSeen(deal_id=d, sim_day=sim_day) for d in deal_ids)
                await s.commit()
        except IntegrityError:  # another run (nightly and POST /offers/learn at once) counted them first
            log.info(f"offer lessons: {body.category} offers already counted by another run")
    if fresh:
        log.info(f"offer lessons day {sim_day}: {len(fresh)} offers, created {created}, merged {merged}")
    return {"offers": len(fresh), "created": created, "merged": merged}
