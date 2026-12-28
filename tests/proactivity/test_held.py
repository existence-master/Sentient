"""Suggestions kept for the next brief, dismissed ones that stay quiet, and power cuts in the middle (#574)."""

from __future__ import annotations

import asyncio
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


def today_at(hour: int) -> tuple[datetime, dict]:
    now = datetime.now(UTC).replace(hour=9, minute=0, second=0, microsecond=0)
    return now, {**EVENT, "start": now.replace(hour=hour).isoformat(), "end": now.replace(hour=hour, minute=30).isoformat()}


@pytest.mark.parametrize("known", [True, False])
async def test_an_event_cancelled_today_interrupts_without_a_model(app, known):
    pro = app.proactivity
    now, event = today_at(15)
    gone = {**event, "status": "cancelled"}
    if known:  # Google may send only the id then
        assert await pro._mark_seen("gcalendar", event)
        gone = {"id": "ev1", "summary": "", "start": None, "status": "cancelled"}
    assert await pro._mark_seen("gcalendar", gone) and not await pro._mark_seen("gcalendar", {"id": "ev1", "status": "cancelled"})
    rec = await pro.process_event("gcalendar", "cancelled_event", gone, now=now)
    assert rec["status"] == "pending" and not app.fake.calls and not app.fake.text_calls
    assert rec["suggestion"]["description"] == '"Budget review" today at 15:00 was cancelled. Check what else depended on it?'
    assert (await rows(app))[0]["reason"] == "It changes your plans for today"


async def test_a_change_notice_lasts_as_long_as_its_event(app):
    pro = app.proactivity
    now, event = today_at(15)
    day = {**EVENT, "id": "day", "summary": "Offsite", "start": now.date().isoformat(), "end": now.date().isoformat()}
    for e in (event, day):
        assert await pro._mark_seen("gcalendar", {**e, "status": "cancelled"})
        assert await pro.process_event("gcalendar", "cancelled_event", {**e, "status": "cancelled"}, now=now)
    assert '"Offsite" today was cancelled' in (await notes(app))[0]["message"]
    assert await pro.expire_stale(now + timedelta(hours=1)) == 0  # the all-day one is not over at midnight
    assert await pro.expire_stale(now + timedelta(hours=7)) == 1
    # held by quiet hours until the event was over: there is nothing left to say
    app.config.proactivity.quiet_hours = "00:00-23:59"
    late = {**event, "id": "ev2", "summary": "Standup", "status": "cancelled"}
    assert (await pro.process_event("gcalendar", "cancelled_event", late, now=now))["status"] == "deferred"
    app.config.proactivity.quiet_hours = ""
    assert await pro.flush_deferred(now + timedelta(hours=7)) == 0 and len(await notes(app)) == 2


async def test_an_event_cancelled_another_day_takes_its_suggestions_along(app):
    pro, event = app.proactivity, {**EVENT, "start": at(48), "end": at(49)}
    await pro._mark_seen("gcalendar", event)
    assert (await suggest(app, event, source="gcalendar"))["status"] == "held"
    gone = {"id": "ev1", "status": "cancelled"}
    assert await pro._mark_seen("gcalendar", gone)
    assert await pro.process_event("gcalendar", "cancelled_event", gone) is None
    assert [r["status"] for r in await rows(app)] == ["replaced"]
    # over already, or organized by the user: nothing to say
    now, over = today_at(8)
    assert await pro.process_event("gcalendar", "cancelled_event", {**over, "id": "e8", "status": "cancelled"}, now=now) is None
    _, mine = today_at(15)
    mine = {**mine, "id": "e9", "status": "cancelled", "organizer_email": "maya@example.com"}
    assert await pro.process_event("gcalendar", "cancelled_event", mine, now=now) is None


async def test_do_it_on_a_kept_suggestion_starts_its_task_once(app):
    await suggest(app, NEWSLETTER, READ_IT)
    brief = await app.proactivity.brief.deliver(kind="evening")
    note_id = next(i for i in brief["items"] if i["section"] == "held")["notification_id"]
    app.fake.json_replies.clear()
    before = {t["task_id"] for t in await app.tasks.list()}
    out = await app.proactivity.act_on_suggestion(note_id, "approve")
    made = [t for t in await app.tasks.list() if t["task_id"] not in before]
    assert out["ok"] and [t["task_id"] for t in made] == [out["task_id"]]
    assert made[0]["original_context"]["notification_id"] == note_id
    note = await app.notifications.get(note_id)
    assert note["payload"]["status"] == "approved" and note["payload"]["task_id"] == out["task_id"]
    assert (await rows(app))[0]["status"] == "approved"
    with pytest.raises(SuggestionError) as again:
        await app.proactivity.act_on_suggestion(note_id, "approve")
    assert again.value.status == 409
    assert "held" not in {i["section"] for i in (await app.proactivity.brief.deliver(kind="evening"))["items"]}


async def test_a_dismissed_item_returns_only_when_something_changed(app):
    rec = await suggest(app, MEETING_EMAIL, answer="NOW")
    await app.proactivity.act_on_suggestion(rec["notification_id"], "dismiss")
    assert await suggest(app, {**MEETING_EMAIL, "id": "m2"}) is None  # the same words again
    last = (await rows(app))[-1]
    assert (last["status"], last["decision"]) == ("dropped", "quiet") and "nothing about it has changed" in last["reason"]
    assert len(await notes(app)) == 1
    prompt = app.fake.calls[-1]["messages"][1]["content"]
    assert ACTIONABLE["suggestion_description"] in prompt and "really changed" not in prompt
    changed = {**MEETING_EMAIL, "id": "m3", "body": "Hi Maya, Tuesday no longer works, can we do Thursday? Jane"}
    for item in (changed, {**changed, "id": "m5", "thread_id": "other", "subject": "Re: " + MEETING_EMAIL["subject"]}):
        # code found the change: the model isn't told to hold the dismissal against it, and it is judged afresh
        rec = await suggest(app, item, answer="NOW")
        assert rec["status"] == "pending" and (await rows(app))[-1]["reason"] == "Sentient judged that it can't wait for your next brief"
        prompt = app.fake.calls[-1]["messages"][1]["content"]
        assert ACTIONABLE["suggestion_description"] not in prompt and "really changed since" in prompt
        await app.store.execute("DELETE FROM proactive_suggestions WHERE id = ?", (rec["id"],))
    # after the quiet time the old dismissal no longer counts
    long_ago = (datetime.now(UTC) - timedelta(days=15)).isoformat()
    await app.store.execute("DELETE FROM proactive_suggestions WHERE status IN ('held', 'dropped')")
    await app.store.execute("UPDATE proactive_suggestions SET actioned_at = ?", (long_ago,))
    assert (await suggest(app, {**MEETING_EMAIL, "id": "m4"}, answer="WAIT"))["status"] == "held"


async def test_a_changed_item_comes_back_even_when_the_model_says_no(app):
    rec = await suggest(app, MEETING_EMAIL, answer="NOW")
    await app.proactivity.act_on_suggestion(rec["notification_id"], "dismiss")
    texts = iter(["Tuesday no longer works, can we do Thursday?", "Actually make that Friday at nine, please",
                  "One more thing about the room we booked"])

    async def next_mail(result):
        app.fake.text_replies.clear()
        app.fake.json_replies[:] = [{"q": "what is known about this"}, result]
        app.fake.text_replies.append("WAIT" if not result.get("actionable") else "some_type")
        mail = {**MEETING_EMAIL, "id": f"n{len(await rows(app))}", "body": next(texts)}
        return await app.proactivity.process_event("gmail", "new_email", mail)

    back = await next_mail({"actionable": False})
    assert back["status"] == "held" and back["suggestion"]["suggestion_type"] == "dismissed_item_changed"
    assert back["suggestion"]["description"].startswith('"Jane Doe: Meeting about Project Phoenix" has changed since')
    # dismissed again: code brings it back once, after that the model has to have something to say
    await app.store.execute("UPDATE proactive_suggestions SET status = 'dismissed', actioned_at = ? WHERE id = ?", (at(0), back["id"]))
    assert await next_mail({"actionable": False}) is None
    low = {**ACTIONABLE, "confidence_score": 0.5, "suggestion_description": "Tell Jane about the room"}
    assert (await next_mail(low))["status"] == "held"  # the dismissals were about other versions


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


async def test_the_minute_check_never_waits_for_a_brief_being_made(app):
    await suggest(app, NEWSLETTER, READ_IT)
    async with app.proactivity.held_lock:
        await asyncio.wait_for(app.proactivity.check_held(), 2)
    assert (await rows(app))[0]["status"] == "held"
