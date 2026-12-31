"""D72: lessons from the B2B agent's offers, written by code, kept apart from the shelf's lessons."""
import httpx
import pytest
import respx

from app import offer_lessons
from tests.fakes import FakeMemory


def offer(id_, outcome, discount=0.1, business_type="cafe", category="bakery"):
    return {"id": id_, "business_type": business_type, "category": category, "outcome": outcome,
            "discount": discount, "business": "Not sent to memory"}


def test_one_lesson_per_business_type_and_category_with_code_written_numbers():
    rows = [offer("a", "taken", 0.1), offer("b", "bargained", 0.2), offer("c", "ignored", 0.05),
            offer("d", "open"), offer("e", "ignored", 0.08, category="dairy"),
            offer("f", "taken", 0.3, business_type="hotel")]
    got = {(b.category, b.situation): (b, ids) for b, ids in offer_lessons.drafts(rows, 4)}
    bakery, ids = got[("b2b:bakery", offer_lessons.situation("cafe", "bakery"))]
    assert ids == ["a", "b", "c"]  # an offer still open teaches nothing yet
    assert bakery.suggested_discount == 0.15 and "bought 2 of 3 bakery offers at about 15% off" in bakery.advice
    assert "1 of them after bargaining" in bakery.advice and bakery.advice.startswith("Cafés")
    assert bakery.evidence == "Day 4: 3 bakery offers to cafés: 1 taken, 1 bargained, 0 no deal, 1 ignored."
    dairy, _ = got[("b2b:dairy", offer_lessons.situation("cafe", "dairy"))]
    assert dairy.suggested_discount is None and "bought none of 1 dairy offers" in dairy.advice
    assert ("b2b:bakery", offer_lessons.situation("hotel", "bakery")) in got
    assert all("Not sent" not in b.model_dump_json() for b, _ in got.values())  # no business names


@pytest.fixture
def stores(migrated, monkeypatch):
    from app.settings import settings
    monkeypatch.setattr(settings, "storefront_url", "http://storefront")
    monkeypatch.setattr(settings, "azure_openai_api_key", "")
    mem, deals = FakeMemory(), {"offers": []}
    with respx.mock(assert_all_called=False) as m:
        m.route(host="memory").mock(side_effect=mem)
        m.route(host="storefront").mock(side_effect=lambda r: httpx.Response(
            200 if r.headers["X-User-Role"] == "viewer" else 403, json=deals))
        yield mem, deals


@pytest.mark.integration
def test_offers_become_a_b2b_lesson_counted_once_then_confirmed_on_a_later_night(client, stores):
    mem, deals = stores
    deals["offers"] = [offer("a", "taken", 0.1), offer("b", "ignored", 0.05), offer("c", "open")]
    first = client.post("/offers/learn/3").json()
    assert first["offers"] == 2 and len(first["created"]) == 1
    [lesson] = mem.lessons.values()
    assert lesson["category"] == "b2b:bakery" and lesson["status"] == "candidate"
    assert client.post("/offers/learn/3").json() == {"offers": 0, "created": [], "merged": []}  # counted once
    deals["offers"] += [offer("d", "bargained", 0.2)]
    again = client.post("/offers/learn/4").json()
    assert again["offers"] == 1 and again["merged"] == [lesson["lesson_id"]] and len(mem.lessons) == 1
    assert "Day 4: 1 bakery offers to cafés: 0 taken, 1 bargained" in mem.lessons[lesson["lesson_id"]]["evidence"]


@pytest.mark.integration
def test_storefront_down_leaves_the_night_alone(client, stores, monkeypatch):
    from app.settings import settings
    monkeypatch.setattr(settings, "storefront_url", "http://nowhere-at-all")
    with respx.mock(assert_all_called=False) as m:
        m.route(host="nowhere-at-all").mock(side_effect=httpx.ConnectError("down"))
        got = client.post("/offers/learn/3").json()
    assert got == {"offers": 0, "error": "ConnectError"}


@pytest.mark.integration
def test_no_offer_lessons_while_learning_is_off(client, stores):
    client.post("/mode", json={"learning": False})
    assert client.post("/offers/learn/3").status_code == 409


@pytest.mark.integration
def test_offers_counted_by_another_run_at_the_same_time_do_not_fail_the_night(client, stores, monkeypatch):
    """The nightly job and POST /offers/learn can overlap: whichever counts an offer second must not raise."""
    from app.db import OfferSeen, Session
    mem, deals = stores
    deals["offers"] = [offer("a", "taken", 0.1)]
    real_embed = offer_lessons.embed

    async def other_run_counts_it_first(text):
        async with Session() as s:
            s.add(OfferSeen(deal_id="a", sim_day=3))
            await s.commit()
        return await real_embed(text)

    monkeypatch.setattr(offer_lessons, "embed", other_run_counts_it_first)
    got = client.post("/offers/learn/3")
    assert got.status_code == 200 and len(got.json()["created"]) == 1
