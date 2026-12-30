from __future__ import annotations

from sentient.channels.base import ChannelError
from sentient.proactivity import followups
from tests.channels.conftest import callback, until


async def test_task_result_is_delivered(tg):
    await tg.pair(42)
    before = len(tg.api.sent("sendMessage"))
    await tg.app.notify("task", "Task 'Morning digest' has finished with status: completed. Details: https://x.y/z",
                        title="Task completed", payload={"task_id": "t1", "event": "run_completed"})
    await until(lambda: len(tg.api.sent("sendMessage")) > before)
    text = tg.api.sent("sendMessage")[-1]["text"]
    assert text.startswith("<b>Task completed</b>") and "Morning digest" in text and "https://" not in text


def handled_notifications(channels, monkeypatch) -> list[int]:
    """The number of chats each notification went to, appended once the delivery listener has handled it."""
    handled: list[int] = []
    deliver = channels.deliver_notification

    async def spy(note: dict) -> int:
        sent = await deliver(note)
        handled.append(sent)
        return sent

    monkeypatch.setattr(channels, "deliver_notification", spy)
    return handled


async def test_delivery_respects_deliver_flag_and_kinds(tg, monkeypatch):
    await tg.pair(42)
    await tg.app.channels.set_deliver("telegram", "42", False)
    handled = handled_notifications(tg.app.channels, monkeypatch)
    before = len(tg.api.sent("sendMessage"))
    await tg.app.notify("task", "done", title="Task completed", payload={"task_id": "t1", "event": "run_completed"})
    await until(lambda: handled)  # the delivery listener handled it while delivery was off
    assert handled == [0] and len(tg.api.sent("sendMessage")) == before
    await tg.app.channels.set_deliver("telegram", "42", True)
    await tg.app.notify("info", "Just so you know", title="FYI")
    await tg.app.notify("task", "second", title="Task failed", payload={"task_id": "t2", "event": "run_failed"})
    await until(lambda: len(tg.api.sent("sendMessage")) > before)
    texts = [p["text"] for p in tg.api.sent("sendMessage")[before:]]
    assert len(texts) == 1 and "Task failed" in texts[0]


async def test_plan_approval_buttons(tg, monkeypatch):
    await tg.pair(42)
    approved: list[str] = []

    async def approve(task_id: str) -> dict:
        approved.append(task_id)
        return {"task_id": task_id, "status": "processing"}

    monkeypatch.setattr(tg.app.tasks, "approve", approve)
    await tg.app.notify("task", "I've created a new plan for you: 'Weekly report'", title="Plan ready for approval",
                        payload={"task_id": "t9", "event": "approval_needed"})
    await until(lambda: bool(tg.api.button_messages()))
    msg = tg.api.button_messages()[-1]
    buttons = msg["reply_markup"]["inline_keyboard"][0]
    assert [b["text"] for b in buttons] == ["Approve plan", "Decline"]
    tg.ch.dispatch(callback(42, msg["_id"], buttons[0]["callback_data"]))
    await tg.ch.wait_idle()
    assert approved == ["t9"]
    assert tg.api.sent("answerCallbackQuery")[-1]["text"] == "Plan approved"
    assert "<b>Plan approved</b>" in tg.api.screen()[-1]


async def test_plan_resolved_elsewhere_settles_buttons(tg):
    await tg.pair(42)
    note = await tg.app.notify("task", "New plan", title="Plan ready for approval",
                               payload={"task_id": "t9", "event": "approval_needed"})
    await until(lambda: bool(tg.api.button_messages()))
    msg = tg.api.button_messages()[-1]
    await tg.app.notifications.update_payload(note["id"], {**note["payload"], "status": "declined"})
    await until(lambda: any(p["message_id"] == msg["_id"] for p in tg.api.sent("editMessageText")))
    assert "<b>Plan declined</b>" in tg.api.screen()[-1]


async def test_suggestion_dismiss_uses_proactivity_service(tg):
    await tg.pair(42)
    suggestion = {"suggestion_type": "draft_email_reply", "description": "Draft a reply to Jane",
                  "action_details": {"action_type": "draft_email"}, "reasoning": "r", "confidence": 0.8,
                  "source_event": {"source": "gmail", "event_type": "new_email", "summary": "Jane: Tuesday?"}}
    note = await tg.app.notify("proactive", "Draft a reply to Jane confirming Tuesday", title="Suggestion from Gmail",
                               payload={"suggestion": suggestion, "status": "pending", "task_id": None})
    await until(lambda: bool(tg.api.button_messages()))
    msg = tg.api.button_messages()[-1]
    buttons = msg["reply_markup"]["inline_keyboard"][0]
    assert [b["text"] for b in buttons] == ["Approve", "Dismiss"]
    assert buttons[1]["callback_data"] == f"sg:d:{note['id']}"
    tg.ch.dispatch(callback(42, msg["_id"], buttons[1]["callback_data"]))
    await tg.ch.wait_idle()
    assert tg.api.sent("answerCallbackQuery")[-1]["text"] == "Dismissed"
    stored = await tg.app.notifications.get(note["id"])
    assert stored["payload"]["status"] == "dismissed" and stored["read"] is True
    # pressing again reports the conflict from the proactivity service
    tg.ch.dispatch(callback(42, msg["_id"], buttons[0]["callback_data"]))
    await tg.ch.wait_idle()
    assert "already dismissed" in tg.api.sent("answerCallbackQuery")[-1]["text"]


async def test_background_subagent_summary_goes_to_its_chat_once(tg):
    chat = await tg.pair(42)
    before = len(tg.api.sent("sendMessage"))
    tg.app.bus.publish("subagent.updated", {
        "subagent_id": "sa1", "session_id": chat["session_id"], "status": "completed", "background": True,
        "goal": "Research flights to Goa", "summary": "Cheapest is IndiGo on Friday.",
    })
    await until(lambda: len(tg.api.sent("sendMessage")) > before)
    assert "Background work finished" in tg.api.screen()[-1] and "IndiGo" in tg.api.screen()[-1]
    await tg.app.notify("info", "Research flights to Goa is done", title="Background work finished",
                        payload={"subagent_id": "sa1", "session_id": chat["session_id"]})
    await tg.app.notify("task", "x", title="Task failed", payload={"task_id": "t", "event": "run_failed"})
    await until(lambda: "Task failed" in tg.api.screen()[-1])
    assert len(tg.api.sent("sendMessage")) == before + 2  # the subagent notification was not repeated


async def test_a_helper_result_reaches_its_chat_with_a_card_number_masked(tg):
    chat = await tg.pair(42)
    tg.app.bus.publish("subagent.updated", {
        "subagent_id": "sa2", "session_id": chat["session_id"], "status": "completed", "background": True,
        "goal": "Find the card", "summary": "It is 4242 4242 4242 4242.",
    })
    await until(lambda: "Background work finished" in tg.api.screen()[-1])
    assert "It is [card number ending 4242]." in tg.api.screen()[-1]


async def test_daily_brief_is_delivered_when_enabled(tg, monkeypatch):
    await tg.pair(42)
    brief = {"day": "2026-10-12", "title": "Your Daily Brief for Monday",
             "sections": [{"id": "calendar", "label": "Calendar", "feedback": None}],
             "items": [{"id": "calendar-1", "section": "calendar", "text": "09:30 Design review",
                        "link": "https://calendar.google.com/event?eid=ev1", "why": "On your calendar today", "feedback": None}],
             "skipped": [], "expires_at": "2026-10-13T00:00:00+00:00"}
    handled = handled_notifications(tg.app.channels, monkeypatch)
    before = len(tg.api.sent("sendMessage"))
    tg.app.config.channels.deliver_briefs = False
    await tg.app.notify("brief", "- 09:30 Design review", title=brief["title"], payload={"brief": brief, "status": "active"})
    await until(lambda: handled)  # the delivery listener handled it while briefs were off
    assert handled == [0] and len(tg.api.sent("sendMessage")) == before
    tg.app.config.channels.deliver_briefs = True
    await tg.app.notify("brief", "- 09:30 Design review", title=brief["title"], payload={"brief": brief, "status": "active"})
    await until(lambda: len(tg.api.sent("sendMessage")) > before)
    text = tg.api.sent("sendMessage")[-1]["text"]
    assert text.startswith("<b>Your Daily Brief for Monday</b>") and "<b>Calendar</b>" in text
    assert '<a href="https://calendar.google.com/event?eid=ev1">09:30 Design review</a>' in text


# ---------------------------------------------------------------------------- suggestions kept for the brief (#596)
async def _brief_with_kept(app, *suggestions: dict) -> list[dict]:
    """A brief that lists these suggestions, whose own notifications were made silently, as the engine does it."""
    kept = [
        await app.notifications.create("proactive", s["description"], title=f"Suggestion {n}", silent=True,
                                       payload={"suggestion": s, "status": "pending", "task_id": None})
        for n, s in enumerate(suggestions, 1)
    ]
    items = [{"id": "c1", "section": "calendar", "text": "09:30 Design review", "feedback": None}]
    items += [{"id": f"h{n}", "section": "held", "text": s["description"], "notification_id": note["id"], "feedback": None}
              for n, (s, note) in enumerate(zip(suggestions, kept, strict=True), 1)]
    brief = {"day": "2026-12-29", "title": "Your Evening Brief", "kind": "evening", "items": items, "skipped": [],
             "sections": [{"id": "calendar", "label": "Calendar"}, {"id": "held", "label": "Kept for this brief"}]}
    await app.notify("brief", "x", title=brief["title"], payload={"brief": brief, "status": "active"})
    return kept


def _kept(description: str, **extra) -> dict:
    return {"suggestion_type": "save_reading", "description": description, "action_details": {}, "confidence": 0.8,
            "source_event": {"source": "gmail", "event_type": "new_email", "summary": description}, **extra}


async def test_kept_suggestions_follow_the_brief_and_each_is_answered_once(tg, monkeypatch):
    acted = []

    async def act(notification_id, action):
        acted.append((notification_id, action))
        note = await tg.app.notifications.get(notification_id)
        status = "approved" if action == "approve" else "dismissed"
        await tg.app.notifications.update_payload(notification_id, {**note["payload"], "status": status})
        return {"task_id": "t1"} if action == "approve" else {}

    monkeypatch.setattr(tg.app.proactivity, "act_on_suggestion", act)
    await tg.pair(42)
    first, second, third = await _brief_with_kept(
        tg.app, _kept("Save the plant ideas"), _kept("File the receipt"), _kept("Book the room"))
    await until(lambda: len(tg.api.button_messages()) == 3)
    brief = next(p["text"] for p in tg.api.sent("sendMessage") if "Your Evening Brief" in p["text"])
    assert "09:30 Design review" in brief and "What's still open follows below." in brief and "plant ideas" not in brief
    one, two, three = tg.api.button_messages()
    assert "Save the plant ideas" in one["text"] and "File the receipt" in two["text"]
    assert [b["callback_data"] for b in one["reply_markup"]["inline_keyboard"][0]] == [f"sg:a:{first['id']}", f"sg:d:{first['id']}"]
    tg.ch.dispatch(callback(42, one["_id"], f"sg:a:{first['id']}"))
    tg.ch.dispatch(callback(42, two["_id"], f"sg:d:{second['id']}"))
    await tg.ch.wait_idle()
    assert sorted(acted) == sorted([(first["id"], "approve"), (second["id"], "dismiss")])
    # answered in the app: the chat's buttons give way to the outcome
    await act(third["id"], "dismiss")
    await until(lambda: any(p["message_id"] == three["_id"] for p in tg.api.sent("editMessageText")))
    edits = {p["message_id"]: p["text"] for p in tg.api.sent("editMessageText")}
    assert "Approved" in edits[one["_id"]] and "Dismissed" in edits[two["_id"]] and "Dismissed" in edits[three["_id"]]


async def test_a_kept_suggestion_that_cannot_be_sent_is_still_told(tg, monkeypatch):
    await tg.pair(42)
    real = tg.ch.send_markdown

    async def flaky(chat_id, md, buttons=None, **kw):
        if buttons and "File the receipt" in md:
            raise ChannelError("Telegram is busy")
        return await real(chat_id, md, buttons, **kw)

    monkeypatch.setattr(tg.ch, "send_markdown", flaky)
    await _brief_with_kept(tg.app, _kept("Save the plant ideas"), _kept("File the receipt"))
    await until(lambda: any("Answer these in Sentient" in p["text"] for p in tg.api.sent("sendMessage")))
    [button] = tg.api.button_messages()
    last = tg.api.sent("sendMessage")[-1]["text"]
    assert "Save the plant ideas" in button["text"] and "File the receipt" in last and "plant ideas" not in last


async def test_a_number_named_in_another_field_stays_hidden_when_the_buttons_cannot_be_sent(tg, monkeypatch):
    await tg.pair(42)
    real = tg.ch.send_markdown

    async def flaky(chat_id, md, buttons=None, **kw):
        if buttons:
            raise ChannelError("Telegram is busy")
        return await real(chat_id, md, buttons, **kw)

    monkeypatch.setattr(tg.ch, "send_markdown", flaky)
    await _brief_with_kept(tg.app, _kept("Archive 123456789", source_event={
        "source": "gmail", "event_type": "new_email", "summary": "Passport number: 123456789"}))
    await until(lambda: any("Answer these in Sentient" in p["text"] for p in tg.api.sent("sendMessage")))
    last = tg.api.sent("sendMessage")[-1]["text"]
    assert "Archive" in last and "123456789" not in last


async def test_a_suggestion_answered_while_the_brief_is_sent_is_not_asked_again(tg, monkeypatch):
    await tg.pair(42)
    real, kept = tg.ch.send_markdown, []

    async def slow(chat_id, md, buttons=None, **kw):
        if "still open" in md:
            note = await tg.app.notifications.get(kept[0]["id"])
            await tg.app.notifications.update_payload(note["id"], {**note["payload"], "status": "dismissed"})
        return await real(chat_id, md, buttons, **kw)

    async def find(note):
        kept[:] = await found(note)
        return kept

    found = tg.app.channels._kept_suggestions
    monkeypatch.setattr(tg.app.channels, "_kept_suggestions", find)
    monkeypatch.setattr(tg.ch, "send_markdown", slow)
    handled = handled_notifications(tg.app.channels, monkeypatch)
    await _brief_with_kept(tg.app, _kept("Save the plant ideas"), _kept("File the receipt"))
    await until(lambda: handled)
    assert ["File the receipt" in m["text"] for m in tg.api.button_messages()] == [True]


async def test_kept_suggestions_stay_lines_in_the_brief_when_suggestions_are_off(tg, monkeypatch):
    await tg.pair(42)
    tg.app.config.channels.deliver_suggestions = False
    handled = handled_notifications(tg.app.channels, monkeypatch)
    await _brief_with_kept(tg.app, _kept("Save the plant ideas"))
    await until(lambda: handled)
    assert handled == [1] and tg.api.button_messages() == []
    assert "Kept for this brief" in tg.api.screen()[-1] and "Save the plant ideas" in tg.api.screen()[-1]


async def test_only_suggestions_still_open_follow_the_brief(tg, monkeypatch):
    await tg.pair(42)
    real = tg.app.channels._kept_suggestions

    async def answered_meanwhile(note):
        for i in note["payload"]["brief"]["items"]:
            if i["text"] == "File the receipt":
                old = await tg.app.notifications.get(i["notification_id"])
                await tg.app.notifications.update_payload(old["id"], {**old["payload"], "status": "dismissed"})
        return await real(note)

    monkeypatch.setattr(tg.app.channels, "_kept_suggestions", answered_meanwhile)
    handled = handled_notifications(tg.app.channels, monkeypatch)
    await _brief_with_kept(tg.app, _kept("Save the plant ideas"), _kept("File the receipt"))
    await until(lambda: handled)
    assert ["Save the plant ideas" in m["text"] for m in tg.api.button_messages()] == [True]
    assert any("What's still open follows below." in p["text"] for p in tg.api.sent("sendMessage"))


async def test_a_follow_up_shows_its_whole_draft_before_approve(tg):
    """Approve sends the draft as it is, so nothing of it may be cut or left out."""
    await tg.pair(42)
    draft = "Hi Jane,\n" + "the plan is ready. " * 60 + "\nIt is at https://example.com/plan\nThe last line."
    s = _kept("Reply to Jane", follow_up={"draft": draft, "kind": "waiting_on_you"})
    await tg.app.notify("proactive", followups.notification_message(s), title="Gmail: Jane",
                        payload={"suggestion": s, "status": "pending", "task_id": None})
    await until(lambda: bool(tg.api.button_messages()))
    sent = " ".join(p["text"] for p in tg.api.sent("sendMessage"))
    assert sent.count("the plan is ready.") == 60 and "https://example.com/plan" in sent and "The last line." in sent


# ---------------------------------------------------------------------------- rules from chat (#130)
NEVER_TRASH = {"keys": ["gmail_trash"], "rule": "never"}


async def test_rule_proposal_comes_back_to_telegram_and_a_tap_makes_the_rule(tg, llm):
    await tg.pair(42)
    llm.replies, llm.json_replies = ["Understood."], [NEVER_TRASH]
    await tg.say(42, "never delete my emails")
    await until(lambda: any("Make this a rule?" in p["text"] for p in tg.api.button_messages()))
    msg = next(p for p in tg.api.button_messages() if "Make this a rule?" in p["text"])
    assert "Never: Gmail &gt; Trash" in msg["text"] or "Never: Gmail > Trash" in msg["text"]
    buttons = msg["reply_markup"]["inline_keyboard"][0]
    assert [b["text"] for b in buttons] == ["Make it a rule", "Not now"]
    tg.ch.dispatch(callback(42, msg["_id"], buttons[0]["callback_data"]))
    await tg.ch.wait_idle()
    assert tg.app.config.tools.approvals.rules == {"gmail_trash": "never"}
    assert tg.api.sent("answerCallbackQuery")[-1]["text"].startswith("Made it a rule")
    assert "Made it a rule" in tg.api.screen()[-2] or "Made it a rule" in tg.api.screen()[-1]
    sid = (await tg.app.channels.store.chat("telegram", "42"))["session_id"]
    assert [p["status"] for p in await tg.app.chat_rules.list(sid, None)] == ["accepted"]


async def test_rule_proposal_answered_on_the_desktop_settles_the_telegram_message(tg, llm):
    await tg.pair(42)
    llm.replies, llm.json_replies = ["Understood."], [NEVER_TRASH]
    await tg.say(42, "never delete my emails")
    await until(lambda: any("Make this a rule?" in p["text"] for p in tg.api.button_messages()))
    msg = next(p for p in tg.api.button_messages() if "Make this a rule?" in p["text"])
    sid = (await tg.app.channels.store.chat("telegram", "42"))["session_id"]
    [proposal] = await tg.app.chat_rules.list(sid)
    await tg.app.chat_rules.decide(proposal["id"], "decline")
    await until(lambda: any(p["message_id"] == msg["_id"] for p in tg.api.sent("editMessageText")))
    edit = [p for p in tg.api.sent("editMessageText") if p["message_id"] == msg["_id"]][-1]
    assert "Not now" in edit["text"] and tg.app.config.tools.approvals.rules == {}
    # a late tap on the old message changes nothing
    tg.ch.dispatch(callback(42, msg["_id"], f"rp:a:{proposal['id']}"))
    await tg.ch.wait_idle()
    assert tg.api.sent("answerCallbackQuery")[-1]["text"] == "This was already answered"
    assert tg.app.config.tools.approvals.rules == {}
