"""Suggestions kept for the next brief, dismissed ones that stay quiet, and power cuts in the middle (#574)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from sentient.app import SentientApp
from sentient.proactivity.service import SuggestionError
from tests.conftest import FakeProvider
from tests.proactivity.conftest import ACTIONABLE, MEETING_EMAIL, FakeIntegrations, script_pipeline

NEWSLETTER = {"id": "n1", "thread_id": "tn", "from": "Garden Notes <notes@example.com>", "subject": "Ten plants for shade",
              "snippet": "This week: ferns", "body": "This week: ferns, hostas and more. Manage your preferences here."}
READ_IT = {**ACTIONABLE, "suggestion_description": "Save the shade plant ideas to your garden notes",
           "suggestion_type_description": "Saves reading for later"}
EVENT = {"id": "ev1", "summary": "Budget review", "organizer_email": "jane@acme.com", "status": "confirmed"}


def at(hours: float) -> str:
    return (datetime.now(UTC) + timedelta(hours=hours)).isoformat()


@pytest.fixture
async def app(config, isolated_home, monkeypatch):
    a = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "held.db", enable_background=False)
    await a.start()
    monkeypatch.setattr(a, "integrations", FakeIntegrations())
    a.config.proactivity.context_agent_rounds = 0
    a.config.assistant.timezone = "UTC"
    a.fake = a.llm
    # one brief, 9 hours from now
    await a.proactivity.brief.setup({"kind": "evening"})
    task = await a.proactivity.brief.task("evening")
    await a.store.execute("UPDATE tasks SET next_execution_at = ? WHERE id = ?", (at(9), task["task_id"]))
    yield a
    await a.stop()


async def suggest(app, item, result=ACTIONABLE, stype="save_reading", answer: str | None = None, source="gmail"):
    script_pipeline(app.fake, result, type_name=stype)
    if answer is not None:
        app.fake.text_replies.append(answer)
    return await app.proactivity.process_event(source, "new_email", item)


async def rows(app, columns="status, decision, reason, notification_id, brief_id"):
    return [dict(r) for r in await app.store.fetchall(f"SELECT {columns} FROM proactive_suggestions ORDER BY rowid")]


async def notes(app, kind="proactive"):
    return [n for n in await app.notifications.list() if n["kind"] == kind]


async def test_a_newsletter_waits_and_the_brief_shows_it_with_working_buttons(app):
    rec = await suggest(app, NEWSLETTER, READ_IT)
    assert rec["status"] == "held" and await notes(app) == []
    assert "newsletter" in (await rows(app))[0]["reason"]
    await app.proactivity.flush_deferred()
    await app.proactivity.check_held()
    assert await notes(app) == [] and (await app.proactivity.status())["held_for_brief"] == 1

    preview = await app.proactivity.brief.build(kind="evening")  # reading it out changes nothing
    assert preview["items"][-1]["section"] == "held" and (await rows(app))[0]["status"] == "held"

    brief = await app.proactivity.brief.deliver(kind="evening")
    assert brief["sections"][-1] == {"id": "held", "label": "Kept for this brief", "feedback": None}
    line = [i for i in brief["items"] if i["section"] == "held"]
    assert [i["text"] for i in line] == [READ_IT["suggestion_description"]]
    assert [i for i in brief["items"] if i["section"] == "waiting"] == []  # not listed twice
    note = (await notes(app))[0]
    assert note["id"] == line[0]["notification_id"] and note["read"] and note["payload"]["timing"]["decision"] == "brief"
    assert (await rows(app))[0]["status"] == "pending"

    again = await app.proactivity.brief.deliver(kind="evening")  # "Make one now" keeps it while it is unanswered
    assert [i["notification_id"] for i in again["items"] if i["section"] == "held"] == [note["id"]]
    assert await app.proactivity.act_on_suggestion(note["id"], "dismiss") == {"ok": True}
    assert "held" not in {i["section"] for i in (await app.proactivity.brief.deliver(kind="evening"))["items"]}
    assert len(await notes(app)) == 1


async def test_the_model_answers_only_the_unclear_ones(app):
    assert (await suggest(app, MEETING_EMAIL, answer="NOW"))["status"] == "pending"
    question = app.fake.text_calls[-1]["messages"][1]["content"]
    assert "Reply NOW or WAIT" in question and len(question) < 1200
    wait = {**MEETING_EMAIL, "id": "m2", "body": "Shall we plan the summer trip some day?"}
    other = {**ACTIONABLE, "suggestion_description": "Collect ideas for the summer trip"}
    assert (await suggest(app, wait, other, answer="WAIT"))["status"] == "held"
    none = {**MEETING_EMAIL, "id": "m3", "body": "Here is the recipe you liked."}
    third = {**ACTIONABLE, "suggestion_description": "Keep the lentil soup recipe"}
    assert (await suggest(app, none, third, answer="Hmm, hard to say"))["status"] == "held"
    assert [r["decision"] for r in await rows(app)] == ["now", "brief", "brief"]
    assert "wasn't clear" in (await rows(app))[2]["reason"]


async def test_a_meeting_moved_to_today_interrupts_without_a_model(app):
    pro = app.proactivity
    tomorrow = {**EVENT, "start": at(48), "end": at(49)}
    assert await pro._mark_seen("gcalendar", tomorrow)
    first = await suggest(app, tomorrow, {**ACTIONABLE, "suggestion_description": "Prepare notes for Budget review"}, source="gcalendar")
    assert first["status"] == "held"  # it starts after the brief
    assert not await pro._mark_seen("gcalendar", {**tomorrow, "updated": "x"})  # nothing real changed
    calls = len(app.fake.calls) + len(app.fake.text_calls)
    now = datetime.now(UTC).replace(hour=9, minute=0)
    moved = {**EVENT, "start": now.replace(hour=15).isoformat(), "end": now.replace(hour=16).isoformat()}
    assert await pro._mark_seen("gcalendar", moved) and not await pro._mark_seen("gcalendar", dict(moved))
    rec = await pro.process_event("gcalendar", "new_event", moved, now=now)
    assert rec["status"] == "pending" and len(app.fake.calls) + len(app.fake.text_calls) == calls
    assert "Budget review" in rec["suggestion"]["description"] and "to today at 15:00" in rec["suggestion"]["description"]
    assert [(r["status"], r["decision"]) for r in await rows(app)] == [("replaced", "brief"), ("pending", "now")]
    assert (await rows(app))[1]["reason"] == "It changes your plans for today"


async def test_a_dismissed_item_returns_only_when_something_changed(app):
    rec = await suggest(app, MEETING_EMAIL, answer="NOW")
    await app.proactivity.act_on_suggestion(rec["notification_id"], "dismiss")
    assert await suggest(app, {**MEETING_EMAIL, "id": "m2"}) is None  # the same words again
    last = (await rows(app))[-1]
    assert (last["status"], last["decision"]) == ("dropped", "quiet") and "nothing about it has changed" in last["reason"]
    assert len(await notes(app)) == 1
    changed = {**MEETING_EMAIL, "id": "m3", "body": "Hi Maya, Tuesday no longer works, can we do Thursday? Jane"}
    assert (await suggest(app, changed))["status"] == "held"  # it comes back, without interrupting
    # after the quiet time the old dismissal no longer counts
    long_ago = (datetime.now(UTC) - timedelta(days=15)).isoformat()
    await app.store.execute("DELETE FROM proactive_suggestions WHERE status IN ('held', 'dropped')")
    await app.store.execute("UPDATE proactive_suggestions SET actioned_at = ?", (long_ago,))
    assert (await suggest(app, {**MEETING_EMAIL, "id": "m4"}, answer="WAIT"))["status"] == "held"


async def test_an_unsure_suggestion_is_dropped_with_its_reason(app):
    assert await suggest(app, MEETING_EMAIL, {**ACTIONABLE, "confidence_score": 0.5}) is None
    assert "50% sure, it needs 70%" in (await rows(app))[0]["reason"]
    assert (await app.proactivity.status())["suggestions_today"] == 0


async def test_without_a_brief_it_works_as_before(app):
    held = await suggest(app, NEWSLETTER, READ_IT)
    task = await app.proactivity.brief.task("evening")
    await app.tasks.update(task["task_id"], {"enabled": False})
    assert (await suggest(app, MEETING_EMAIL))["status"] == "pending"  # sent right away, nothing asked
    await app.proactivity.check_held()  # what was held is listed without an alert
    note = next(n for n in await notes(app) if n["message"] == READ_IT["suggestion_description"])
    assert note["read"] and next(r for r in await rows(app, "id, status") if r["id"] == held["id"])["status"] == "pending"


async def test_quiet_hours_still_hold_what_is_urgent(app):
    app.config.proactivity.quiet_hours = "00:00-23:59"
    now = datetime.now(UTC).replace(hour=12)
    script_pipeline(app.fake, ACTIONABLE)
    app.fake.text_replies.append("NOW")
    rec = await app.proactivity.process_event("gmail", "new_email", MEETING_EMAIL, now=now)
    assert rec["status"] == "deferred" and await notes(app) == []
    app.config.proactivity.quiet_hours = ""
    assert await app.proactivity.flush_deferred() == 1 and await app.proactivity.flush_deferred() == 0
    assert len(await notes(app)) == 1


async def test_a_held_item_is_told_when_the_brief_moved_past_its_start(app):
    event = {**EVENT, "start": at(12), "end": at(13)}
    rec = await suggest(app, event, source="gcalendar")
    assert rec["status"] == "held"
    await app.store.execute("UPDATE tasks SET next_execution_at = ?", (at(30),))
    await app.proactivity.check_held()
    assert await app.proactivity.flush_deferred() == 1
    row = (await rows(app))[0]
    assert (row["status"], row["decision"]) == ("pending", "now") and "It starts" in row["reason"]


class PowerCut(BaseException):
    pass


@pytest.mark.parametrize("cut", ["before the brief", "after the brief", "after the list"])
async def test_a_power_cut_while_posting_the_brief_loses_and_repeats_nothing(app, monkeypatch, cut):
    await suggest(app, NEWSLETTER, READ_IT)
    pro, real = app.proactivity, app.notifications.create

    async def create(kind, *args, **kwargs):
        if cut == "before the brief" and kind == "brief":
            raise PowerCut
        out = await real(kind, *args, **kwargs)
        if (cut, kind) in {("after the brief", "brief"), ("after the list", "proactive")}:
            raise PowerCut
        return out

    monkeypatch.setattr(app.notifications, "create", create)
    with pytest.raises(PowerCut):
        await pro.brief.deliver(kind="evening")
    monkeypatch.setattr(app.notifications, "create", real)
    assert (await rows(app))[0]["status"] == "held"
    await pro.check_held()  # the first check after the restart
    row = (await rows(app))[0]
    assert row["status"] == ("pending" if cut == "after the brief" else "held")
    if cut != "after the brief":
        assert row["brief_id"] is None
        brief = await pro.brief.deliver(kind="evening")
        assert [i["notification_id"] for i in brief["items"] if i["section"] == "held"] == [row["notification_id"]]
    assert (await rows(app))[0]["status"] == "pending"
    shown = [n for n in await notes(app, "brief") if "shade plant" in n["message"]]
    assert len(await notes(app)) == 1 and len(shown) == 1


async def test_a_power_cut_while_sending_now_sends_it_once(app, monkeypatch):
    real = app.notifications.create

    async def create(*args, **kwargs):
        await real(*args, **kwargs)
        raise PowerCut

    monkeypatch.setattr(app.notifications, "create", create)
    with pytest.raises(PowerCut):
        await suggest(app, MEETING_EMAIL, answer="NOW")
    monkeypatch.setattr(app.notifications, "create", real)
    assert (await rows(app))[0]["status"] == "deferred"
    await app.proactivity.flush_deferred()
    assert (await rows(app))[0]["status"] == "pending" and len(await notes(app)) == 1
    with pytest.raises(SuggestionError):
        await app.proactivity.act_on_suggestion("missing", "dismiss")
