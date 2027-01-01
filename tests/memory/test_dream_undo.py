"""The dream diary: what each night changed, taking it back, and what a memory needs to be kept for good (#181)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from sentient.app import SentientApp
from sentient.gateway.app import create_app
from sentient.memory.dreaming import DreamRunning
from sentient.memory.facts import question_key
from tests.conftest import FakeProvider
from tests.memory.helpers import add_fact, drain


@pytest.fixture(autouse=True)
def _only_memories(config):
    config.user_model.enabled = False


async def rows(app) -> dict[int, dict]:
    """Every memory as it is, without the time a recall was counted."""
    return {int(r["id"]): dict(r) for r in await app.store.fetchall("SELECT * FROM facts ORDER BY id")}


async def sources(app) -> set[tuple]:
    return {tuple(r) for r in await app.store.fetchall("SELECT fact_id, source, merged_from, ref FROM fact_sources")}


async def logged(app) -> str:
    return json.dumps([dict(r) for r in await app.store.fetchall("SELECT * FROM dream_changes")])


async def busy_night(app) -> dict[str, int]:
    """Two memories that say the same, two that don't agree and a short-term one that keeps coming up."""
    mem = app.memory
    ids = {
        "a": await add_fact(mem, "Maya drinks black coffee every morning", topics=["Personal Identity"]),
        "b": await add_fact(mem, "Every morning Maya drinks black coffee.", topics=["Interests & Lifestyle"], source="file:notes"),
        "old": await add_fact(mem, "Maya lives in Pune", updated_at="2025-01-01T00:00:00+00:00"),
        "new": await add_fact(mem, "Maya lives in Mumbai"),
        "short": await add_fact(mem, "Maya is preparing for a marathon in December", memory_type="short-term"),
    }
    await mem.link_sources(ids["b"], ["app:notion"], refs={"app:notion": {"page": "1"}})
    await app.store.execute(
        "UPDATE facts SET expires_at = ?, recall_count = 3, recall_keys = '[\"a\", \"b\"]' WHERE id = ?",
        ((datetime.now(UTC) + timedelta(days=2)).isoformat(), ids["short"]),
    )
    app.fake.json_replies.append({"conflict": True, "change": "moved"})
    return ids


async def test_a_night_is_listed_and_taken_back(app):
    mem = app.memory
    ids = await busy_night(app)
    before, linked = await rows(app), await sources(app)
    dream = await app.dreaming.run()
    assert [(c["kind"], c["fact_id"], c["can_undo"]) for c in dream["changes"]] == [
        ("merged", ids["a"], True), ("contradiction", ids["new"], True), ("promoted", ids["short"], True)]
    merged, settled, kept = dream["changes"]
    assert (merged["text"], merged["others"]) == (
        "Every morning Maya drinks black coffee.", ["Maya drinks black coffee every morning"])
    assert (settled["text"], settled["others"]) == ("Maya lives in Mumbai", ["Maya lives in Pune"])
    assert kept["text"] == "Maya is preparing for a marathon in December"
    assert len([1 for f in (await rows(app)).values() if f["state"] == "current"]) == 3

    async with app.bus.subscribe() as q:
        done = await app.dreaming.undo(dream["id"])
        events = drain(q)
    assert done["undone"] == 3 and done["skipped"] == []
    assert all(c["undone_at"] and not c["can_undo"] for c in done["dream"]["changes"])
    assert [e["data"]["id"] for e in events if e["type"] == "dream.updated"] == [dream["id"]]
    after = await rows(app)
    # as it was, but the promoted one starts counting again and the settled one's winner says when it was last touched
    before[ids["short"]] |= {"recall_count": 0, "recall_keys": "[]"}
    after[ids["new"]]["updated_at"] = before[ids["new"]]["updated_at"]
    assert after == before and await sources(app) == linked
    found = [m["id"] for m in await mem.recall("black coffee every morning", top_k=5, min_similarity=0.0)]
    assert {ids["a"], ids["b"]} <= set(found)

    # nothing left to undo, and the next night doesn't do it all again
    assert (await app.dreaming.undo(dream["id"]))["undone"] == 0
    calls = len(app.fake.calls)
    again = await app.dreaming.run()
    assert again["changes"] == [] and not any(c.get("json") for c in app.fake.calls[calls:])


async def test_one_change_only(app):
    ids = await busy_night(app)
    dream = await app.dreaming.run()
    done = await app.dreaming.undo(dream["id"], dream["changes"][1]["id"])
    assert done["undone"] == 1 and [bool(c["undone_at"]) for c in done["dream"]["changes"]] == [False, True, False]
    now = await rows(app)
    assert now[ids["old"]]["state"] == "current" and ids["b"] not in now
    assert await app.dreaming.undo(dream["id"], 999) is None and await app.dreaming.undo("nope") is None


async def test_two_nights_are_undone_newest_first(app):
    mem = app.memory
    a = await add_fact(mem, "Maya drinks black coffee every morning")
    b = await add_fact(mem, "Every morning Maya drinks black coffee.")
    before = await rows(app)
    first = await app.dreaming.run()
    c = await add_fact(mem, "Every morning, Maya drinks black coffee")
    second = await app.dreaming.run()
    assert set(await rows(app)) == {a} and c not in await rows(app)
    assert (await app.dreaming.undo(second["id"]))["undone"] == 1
    assert (await app.dreaming.undo(first["id"]))["undone"] == 1
    now = await rows(app)
    assert set(now) == {a, b, c} and now[a] == before[a] and now[b] == before[b]


async def test_a_memory_edited_since_is_left_alone(app):
    ids = await busy_night(app)
    dream = await app.dreaming.run()
    await app.memory.update_content(ids["a"], "Maya drinks green tea every morning", use_llm=False)
    listed = (await app.dreaming.get(dream["id"]))["changes"]
    assert (listed[0]["can_undo"], listed[0]["reason"]) == (False, "changed")
    done = await app.dreaming.undo(dream["id"])
    assert done["undone"] == 2 and done["skipped"] == [{"id": listed[0]["id"], "reason": "changed"}]
    assert (await rows(app))[ids["a"]]["content"] == "Maya drinks green tea every morning"


async def test_what_ran_out_stays_gone(app):
    ids = await busy_night(app)
    dream = await app.dreaming.run()
    change = dream["changes"][2]["id"]
    await app.store.execute(
        "UPDATE dream_changes SET before = json_set(before, '$.expires_at', '2000-01-01T00:00:00+00:00') WHERE id = ?", (change,))
    done = await app.dreaming.undo(dream["id"], change)
    assert done["undone"] == 0 and done["skipped"][0]["reason"] == "expired"
    assert (await rows(app))[ids["short"]]["memory_type"] == "long-term"


async def test_deleting_a_memory_takes_its_copies_out_of_the_diary(app):
    mem = app.memory
    ids = await busy_night(app)
    first = await app.dreaming.run()
    c = await add_fact(mem, "Maya drinks black coffee, every morning")
    d = await mem.merge_facts(c, "Maya drinks black coffee, every morning", [ids["a"]], dream_id=first["id"])
    assert d is not None and "Every morning Maya drinks black coffee." in await logged(app)
    await mem.erase(c)  # the memory both were folded into, one through the other
    left = await logged(app)
    assert "coffee" not in left and "marathon" not in left  # a live memory's words are never copied
    assert [x["kind"] for x in (await app.dreaming.get(first["id"]))["changes"]] == ["contradiction", "promoted"]
    await mem.erase(ids["old"])
    assert [x["kind"] for x in (await app.dreaming.get(first["id"]))["changes"]] == ["promoted"]


async def test_a_deleted_memorys_words_leave_the_other_copies(app):
    mem = app.memory
    ids = await busy_night(app)
    await app.store.execute("UPDATE facts SET previous_content = 'Maya drinks tea' WHERE id = ?", (ids["a"],))
    tea = await add_fact(mem, "Maya drinks tea")
    await app.dreaming.run()
    assert "drinks tea" in await logged(app)
    await mem.erase(tea)
    assert "drinks tea" not in await logged(app) and "coffee" in await logged(app)


async def test_forgetting_a_source_takes_its_copies_too(app):
    ids = await busy_night(app)
    dream = await app.dreaming.run()
    await app.memory.purge_source("file:notes")
    assert ids["a"] in await rows(app) and "coffee" not in await logged(app)
    assert [c["kind"] for c in (await app.dreaming.get(dream["id"]))["changes"]] == ["contradiction", "promoted"]


async def night(app) -> str:
    """A dream to hang changes on."""
    return (await app.dreaming.run())["id"]


async def last(app) -> int:
    return (await app.store.fetchone("SELECT MAX(id) AS id FROM dream_changes"))["id"]


async def test_a_later_merge_that_keeps_the_words_comes_first(app):
    mem = app.memory
    text = "Maya drinks black coffee"
    a, b, c = [await add_fact(mem, t) for t in (text, "Maya likes the sea", "Maya owns a boat")]
    dream = await night(app)
    await mem.merge_facts(a, text, [b], dream_id=dream)
    first = await last(app)
    await mem.merge_facts(a, text, [c], dream_id=dream)
    second = await last(app)
    assert await mem.dream_changes.undo(first) == "changed"
    assert await mem.dream_changes.undo(second) is None and await mem.dream_changes.undo(first) is None
    assert set(await rows(app)) == {a, b, c}


async def test_a_copy_merged_again_belongs_to_the_later_night(app):
    mem = app.memory
    k, x, c = [await add_fact(mem, t) for t in ("Maya drinks tea", "Maya trinkt Tee", "Maya loves tea")]
    dream = await night(app)
    for keep in (c, k):  # into another memory, and into the same one again
        await mem.merge_translation(k, x, dream_id=dream)
        first = await last(app)
        await mem.unmerge(x)
        await mem.merge_translation(keep, x, dream_id=dream)
        assert await mem.dream_changes.undo(first) == "changed"
        assert (await rows(app))[x]["merged_into"] == keep
        assert await mem.dream_changes.undo(await last(app)) is None


async def test_a_source_learned_again_stays(app):
    mem = app.memory
    a, b = await add_fact(mem, "Maya drinks coffee"), await add_fact(mem, "Maya has coffee", source="file:notes")
    await mem.link_sources(b, ["app:notion"])
    await mem.merge_facts(a, "Maya drinks coffee", [b], dream_id=await night(app))
    await mem.link_sources(a, ["file:notes"])  # the notes say it of this one too
    assert await mem.dream_changes.undo(await last(app)) is None
    assert "file:notes" in await mem.sources_of(a) and "app:notion" not in await mem.sources_of(a)
    assert set(await mem.sources_of(b)) == {"file:notes", "app:notion"}


async def test_a_promotion_taken_back_stays_back_when_its_merge_is(app):
    mem = app.memory
    a, b = [await add_fact(mem, t, memory_type="short-term") for t in ("Maya trains for a marathon", "Maya runs a marathon")]
    dream = await night(app)
    soon = (datetime.now(UTC) + timedelta(days=2)).isoformat()
    await app.store.execute("UPDATE facts SET recall_count = 3, recall_keys = '[\"a\", \"b\"]', expires_at = ? WHERE id = ?", (soon, a))
    await app.store.execute("UPDATE facts SET expires_at = ? WHERE id = ?", (soon, b))
    await mem.merge_facts(a, "Maya trains for a marathon", [b], dream_id=dream)
    await mem.promote_recalled(3, min_queries=2, dream_id=dream)
    done = await app.dreaming.undo(dream)
    assert done["undone"] == 2
    now = (await rows(app))[a]
    assert (now["memory_type"], now["recall_count"], now["recall_keys"]) == ("short-term", 0, "[]")


async def test_deleted_words_leave_what_came_after_too(app):
    mem = app.memory
    x, k, b = [await add_fact(mem, t) for t in ("Maya lives in Pune", "Maya lives in Mumbai", "Maya is in Mumbai")]
    dream = await night(app)
    await mem.supersede(k, x, dream_id=dream)
    await mem.merge_facts(k, "Maya lives in Mumbai", [b], dream_id=dream)
    assert "Pune" in await logged(app)
    await mem.erase(x)
    assert "Pune" not in await logged(app) and "Mumbai" in await logged(app)


async def test_a_merge_that_goes_takes_the_ones_under_it(app):
    mem = app.memory
    a, b, c, d = [await add_fact(mem, t) for t in ("Maya likes tea", "Maya enjoys tea", "Maya loves tea", "Maya owns a boat")]
    dream = await night(app)
    await mem.merge_facts(a, "Maya likes tea", [b], dream_id=dream)
    await mem.merge_facts(c, "Maya loves tea", [a], dream_id=dream)
    top = await last(app)
    await mem.supersede(c, d, dream_id=dream)
    await app.store.execute(
        "UPDATE dream_changes SET before = json_set(before, '$.facts[0].expires_at', '2000-01-01T00:00:00+00:00') WHERE id = ?", (top,))
    await mem.dream_changes.prune(30)
    left = await logged(app)
    assert "enjoys tea" not in left and "contradiction" in left


async def test_a_memory_deleted_during_an_undo_stays_deleted(app, monkeypatch):
    mem = app.memory
    a, b = await add_fact(mem, "Maya likes tea"), await add_fact(mem, "Maya enjoys tea")
    await mem.merge_facts(a, "Maya likes tea", [b], dream_id=await night(app))
    embed, started, go = mem._embed, asyncio.Event(), asyncio.Event()

    async def slow(texts):
        started.set()
        await go.wait()
        return await embed(texts)

    monkeypatch.setattr(mem, "_embed", slow)
    undo = asyncio.create_task(mem.dream_changes.undo(await last(app)))
    await started.wait()
    erase = asyncio.create_task(mem.erase(a))
    await asyncio.sleep(0.05)
    assert not erase.done()  # it waits its turn, so the undo works with what it saw
    go.set()
    assert await undo is None and await erase
    assert a not in await rows(app) and "likes tea" not in await logged(app)


def held(mem, monkeypatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Embedding waits: ``(it started, let it go on)``."""
    embed, started, go = mem._embed, asyncio.Event(), asyncio.Event()

    async def slow(texts):
        vecs = await embed(texts)
        if not started.is_set():
            started.set()
            await go.wait()
        return vecs

    monkeypatch.setattr(mem, "_embed", slow)
    return started, go


async def test_a_memory_deleted_during_a_merge_isnt_kept_by_it(app, monkeypatch):
    mem = app.memory
    a, b = await add_fact(mem, "Maya likes tea"), await add_fact(mem, "Maya enjoys tea")
    dream = await night(app)
    started, go = held(mem, monkeypatch)
    merge = asyncio.create_task(mem.merge_facts(a, "Maya likes tea", [b], dream_id=dream))
    await started.wait()
    assert await mem.erase(b)
    go.set()
    assert await merge is None
    assert "enjoys" not in await logged(app) and set(await rows(app)) == {a}


async def test_an_edit_during_an_undo_wins(app, monkeypatch):
    mem = app.memory
    a, b = await add_fact(mem, "Maya likes tea"), await add_fact(mem, "Maya enjoys tea")
    await mem.merge_facts(a, "Maya likes tea", [b], dream_id=await night(app))
    started, go = held(mem, monkeypatch)
    undo = asyncio.create_task(mem.dream_changes.undo(await last(app)))
    await started.wait()
    await mem.update_content(a, "Maya likes green tea", use_llm=False)
    go.set()
    assert await undo == "changed"
    now = await rows(app)
    assert set(now) == {a} and now[a]["content"] == "Maya likes green tea"


async def test_a_source_forgotten_during_a_merge_is_gone(app, monkeypatch):
    """The dream can't fold a source's memory into another one between the diary's clean-up and the removal."""
    mem = app.memory
    a = await add_fact(mem, "Maya likes tea")
    b = await add_fact(mem, "Maya enjoys tea", source="file:notes")
    dream = await night(app)
    cleaned, go, clean = asyncio.Event(), asyncio.Event(), mem.dream_changes.forget_source

    async def slow(source):
        await clean(source)
        cleaned.set()
        await go.wait()

    monkeypatch.setattr(mem.dream_changes, "forget_source", slow)
    purge = asyncio.create_task(mem.purge_source("file:notes"))
    await cleaned.wait()
    merge = asyncio.create_task(mem.merge_facts(a, "Maya likes tea", [b], dream_id=dream))
    await asyncio.sleep(0.2)
    go.set()
    assert (await purge)["deleted"] == 1 and await merge is None
    assert set(await rows(app)) == {a} and "enjoys" not in await logged(app)
    assert not any(source == "file:notes" for _, source, *_ in await sources(app))


async def test_a_recall_during_a_merge_counts(app, monkeypatch):
    mem = app.memory
    a, b = await add_fact(mem, "Maya likes tea"), await add_fact(mem, "Maya enjoys tea")
    await app.store.execute("UPDATE facts SET recall_count = 1, recall_keys = '[\"old\"]'")
    dream = await night(app)
    started, go = held(mem, monkeypatch)
    merge = asyncio.create_task(mem.merge_facts(a, "Maya likes tea", [b], dream_id=dream))
    await started.wait()
    await app.store.execute("UPDATE facts SET recall_count = 2, recall_keys = '[\"old\", \"new\"]' WHERE id = ?", (b,))
    go.set()
    assert await merge
    now = (await rows(app))[a]
    assert now["recall_count"] == 3 and sorted(json.loads(now["recall_keys"])) == ["new", "old"]


async def test_an_edit_right_after_a_merge_is_not_taken_for_it(app, monkeypatch):
    mem = app.memory
    a, b = await add_fact(mem, "Maya likes tea"), await add_fact(mem, "Maya enjoys tea")
    dream, done = await night(app), mem.dream_changes.done

    async def edited_first(change, **wrote):
        await app.store.execute("UPDATE facts SET content = 'Maya likes green tea', updated_at = '2030-01-01' WHERE id = ?", (a,))
        await done(change, **wrote)

    monkeypatch.setattr(mem.dream_changes, "done", edited_first)
    await mem.merge_facts(a, "Maya likes tea", [b], dream_id=dream)
    assert await mem.dream_changes.undo(await last(app)) == "changed"
    assert (await rows(app))[a]["content"] == "Maya likes green tea"


async def test_changes_in_the_same_clock_tick_go_newest_first(app, monkeypatch):
    mem = app.memory
    a, b, c = [await add_fact(mem, t) for t in ("Maya likes tea", "Maya enjoys tea", "Tea is what Maya likes")]
    dream = await night(app)
    monkeypatch.setattr("sentient.memory.facts.now_iso", lambda: "2027-01-01T00:00:00+00:00")
    await mem.merge_facts(a, "Maya likes tea", [b], dream_id=dream)
    first = await last(app)
    await mem.merge_facts(a, "Maya likes tea", [c], dream_id=dream)
    assert await mem.dream_changes.undo(first) == "changed"
    assert await mem.dream_changes.undo(await last(app)) is None and await mem.dream_changes.undo(first) is None
    assert set(await rows(app)) == {a, b, c}


async def test_settled_contradictions_go_newest_first(app):
    mem = app.memory
    a, b, c = [await add_fact(mem, f"Maya lives in {t}") for t in ("Mumbai", "Pune", "Delhi")]
    before, dream = await rows(app), await night(app)
    await mem.supersede(a, b, dream_id=dream)
    first = await last(app)
    await mem.supersede(a, c, dream_id=dream)
    assert await mem.dream_changes.undo(first) == "changed"
    assert await mem.dream_changes.undo(await last(app)) is None and await mem.dream_changes.undo(first) is None
    assert await rows(app) == before


async def test_a_merge_kept_for_good_since_is_left_alone(app):
    mem = app.memory
    a, b = [await add_fact(mem, t, memory_type="short-term") for t in ("Maya likes tea", "Maya enjoys tea")]
    await mem.merge_facts(a, "Maya likes tea", [b], dream_id=await night(app))
    await mem.update_content(a, "Maya likes tea", use_llm=False)  # the same words, kept for the long term
    assert (await rows(app))[a]["memory_type"] == "long-term"
    assert await mem.dream_changes.undo(await last(app)) == "changed"
    assert (await rows(app))[a]["memory_type"] == "long-term"


async def test_an_edited_promotion_is_left_alone(app):
    mem = app.memory
    a, b = [await add_fact(mem, t, memory_type="short-term") for t in ("Maya trains for a marathon", "Maya reads Dune")]
    await app.store.execute("UPDATE facts SET recall_count = 3, recall_keys = '[\"a\", \"b\"]'")
    dream = await night(app)
    await mem.promote_recalled(3, min_queries=2, dream_id=dream)
    await mem.update_content(a, "Maya ran a marathon", use_llm=False)
    await app.dreaming.undo(dream)
    now = await rows(app)
    assert (now[a]["memory_type"], now[b]["memory_type"]) == ("long-term", "short-term")


async def test_a_promotion_from_before_a_settled_contradiction(app):
    mem = app.memory
    a = await add_fact(mem, "Maya lives in Mumbai", memory_type="short-term")
    await app.store.execute("UPDATE facts SET recall_count = 3, recall_keys = '[\"a\", \"b\"]'")
    before = await rows(app)
    first = await night(app)
    await mem.promote_recalled(3, min_queries=2, dream_id=first)
    promoted = await last(app)
    b = await add_fact(mem, "Maya lives in Pune")
    await mem.supersede(a, b, dream_id=first)
    assert await mem.dream_changes.undo(promoted) == "changed"
    assert await mem.dream_changes.undo(await last(app)) is None and await mem.dream_changes.undo(promoted) is None
    assert (await rows(app))[a]["updated_at"] == before[a]["updated_at"]


async def test_deleting_reaches_through_a_translation(app):
    mem = app.memory
    k, x, y, z = [await add_fact(mem, t) for t in ("Maya drinks tea", "Maya trinkt Tee", "Maya trinkt gern Tee", "Maya owns a boat")]
    dream = await night(app)
    await mem.merge_facts(x, "Maya trinkt Tee", [y], dream_id=dream)
    await mem.merge_translation(k, x, dream_id=dream)
    assert "gern" in await logged(app)
    await mem.erase(z)
    assert "gern" in await logged(app)
    await mem.erase(k)
    assert "trinkt" not in await logged(app)


@pytest.mark.parametrize("kind", ["merged", "language", "contradiction", "promoted"])
async def test_an_undo_that_fails_halfway_can_be_done_again(app, monkeypatch, kind):
    mem = app.memory
    a, b = [await add_fact(mem, t, memory_type="short-term") for t in ("Maya likes tea", "Maya enjoys tea")]
    await app.store.execute("UPDATE facts SET recall_count = 3, recall_keys = '[\"a\", \"b\"]' WHERE id = ?", (a,))
    dream, before = await night(app), await rows(app)
    if kind == "merged":
        await mem.merge_facts(a, "Maya likes tea", [b], dream_id=dream)
    elif kind == "language":
        await mem.merge_translation(a, b, dream_id=dream)
    elif kind == "contradiction":
        await mem.supersede(a, b, dream_id=dream)
    else:
        await mem.promote_recalled(3, min_queries=2, dream_id=dream)
    change, after = await last(app), await rows(app)
    await app.store.execute("CREATE TRIGGER broken BEFORE UPDATE OF undone_at ON dream_changes BEGIN SELECT RAISE(ABORT, 'disk full'); END")
    with pytest.raises(Exception, match="disk full"):
        await mem.dream_changes.undo(change)
    assert await rows(app) == after and not await mem.kept_apart()
    await app.store.execute("DROP TRIGGER broken")
    assert await mem.dream_changes.undo(change) is None
    assert {i: r["content"] for i, r in (await rows(app)).items()} == {i: r["content"] for i, r in before.items()}
    assert bool(await mem.kept_apart()) == (kind != "promoted")


async def test_what_was_undone_before_a_failure_is_shown(app, monkeypatch):
    await busy_night(app)
    dream = await app.dreaming.run()
    unsettle = app.memory.dream_changes._unsettle

    async def broken(*_):
        raise RuntimeError("no model")

    monkeypatch.setattr(app.memory.dream_changes, "_unsettle", broken)
    async with app.bus.subscribe() as q:
        with pytest.raises(RuntimeError):
            await app.dreaming.undo(dream["id"])
        [event] = [e for e in drain(q) if e["type"] == "dream.updated"]
    assert [bool(c["undone_at"]) for c in event["data"]["changes"]] == [False, False, True]
    monkeypatch.setattr(app.memory.dream_changes, "_unsettle", unsettle)
    assert (await app.dreaming.undo(dream["id"]))["undone"] == 2


def test_word_order_never_makes_a_new_question():
    assert question_key("क्या पढ़ रही है") == question_key("पढ़ रही है क्या") != question_key("पढ़ रही है")


async def test_copies_go_after_a_while(app):
    ids = await busy_night(app)
    dream = await app.dreaming.run()
    await app.store.execute(
        "UPDATE dream_changes SET before = json_set(before, '$.facts[1].expires_at', '2000-01-01T00:00:00+00:00')"
        " WHERE kind = 'merged'")
    await app.memory.purge_expired()  # one of the merged memories would have run out
    assert "coffee" not in await logged(app)
    old = (datetime.now(UTC) - timedelta(days=app.config.dreaming.undo_days + 1)).isoformat()
    await app.store.execute("UPDATE dream_changes SET at = ?", (old,))
    await app.memory.purge_expired()
    assert (await app.dreaming.get(dream["id"]))["changes"] == [] and ids["short"] in await rows(app)


async def test_the_same_question_does_not_keep_a_memory(app):
    mem = app.memory
    fid = await add_fact(mem, "Maya is reading Dune this month", memory_type="short-term")
    for _ in range(5):  # a routine asks the same thing every day
        await mem.recall("what is Maya reading", min_similarity=0.0)
    dream = await app.dreaming.run()
    assert dream["stats"]["promoted"] == 0 and (await mem.get_fact(fid))["memory_type"] == "short-term"
    await mem.recall("suggest a book like the last one", min_similarity=0.0)
    dream = await app.dreaming.run()
    assert dream["stats"]["promoted"] == 1 and (await mem.get_fact(fid))["memory_type"] == "long-term"
    assert question_key("What is Maya reading?") == question_key("reading, Maya")
    assert question_key("क्या पढ़ रही है") != question_key("कहाँ रहती है")


def test_undo_routes(config, isolated_home, monkeypatch):
    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", "test-token")
    config.user_model.enabled = False
    core = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "undo.db", enable_background=False)
    core.fake = core.llm
    with TestClient(create_app(core)) as client:
        client.headers.update({"Authorization": "Bearer test-token"})
        client.portal.call(busy_night, core)
        dream = client.portal.call(core.dreaming.run)
        listed = client.get("/api/memories/dreams").json()
        assert listed[0]["changes"][0]["can_undo"] is True
        url = f"/api/memories/dreams/{dream['id']}/undo"
        one = client.post(url, json={"change_id": listed[0]["changes"][2]["id"]})
        assert one.status_code == 200 and one.json()["undone"] == 1
        rest = client.post(url).json()
        assert rest["undone"] == 2 and all(c["undone_at"] for c in rest["dream"]["changes"])
        assert client.post("/api/memories/dreams/nope/undo").status_code == 404
        core.dreaming._current = "another"
        assert client.post(url).status_code == 409


async def test_nothing_is_undone_while_a_dream_runs(app):
    dream = await app.dreaming.run()
    app.dreaming._current = "another"
    with pytest.raises(DreamRunning):
        await app.dreaming.undo(dream["id"])
