"""Undo and Send now buttons in a messaging app, and readable previews on its approval messages (#142)."""

from __future__ import annotations

import json

from sentient.llm.events import ApprovalRequest, UndoWindow
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool
from tests.channels.conftest import callback, until, update
from tests.conftest import tool_call

SENT: list[str] = []


@tool("mail_send_email", risk=Risk.send)
async def mail_send_email(ctx: ToolContext, to: str, subject: str = "", body: str = "") -> dict:
    """Send an email."""
    SENT.append(to)
    return {"sent": True}


class Mail(ToolPlugin):
    id = "mail"
    display_name = "Mail"
    tools = [mail_send_email]


SEND = tool_call("mail_send_email", to="sam@example.com", subject="Lunch", body="Friday at 1?")


async def test_undo_button_stops_the_send(tg, llm):
    SENT.clear()
    tg.app.registry.register(Mail())
    tg.app.config.tools.approvals.undo_seconds = 30
    await tg.pair(42)
    llm.replies = [[SEND], "Okay, I didn't send it."]
    tg.ch.dispatch(update(42, "email sam@example.com about lunch"))
    await until(lambda: bool(tg.api.button_messages()))
    msg = tg.api.button_messages()[-1]
    keyboard = msg["reply_markup"]["inline_keyboard"]
    assert [b["text"] for row in keyboard for b in row] == ["Undo", "Send now"]
    assert "sending in 30 s" in msg["text"] and "To: sam@example.com" in msg["text"] and "Friday at 1?" in msg["text"]
    tg.ch.dispatch(callback(42, msg["_id"], keyboard[0][0]["callback_data"]))
    await tg.ch.wait_idle()
    assert tg.api.sent("answerCallbackQuery")[-1]["text"] == "Undone. Nothing was sent."
    assert SENT == []
    assert tg.api.screen()[-1] == "Okay, I didn't send it."
    # pressing again: it is no longer waiting
    tg.ch.dispatch(callback(42, msg["_id"], keyboard[0][0]["callback_data"]))
    await tg.ch.wait_idle()
    assert tg.api.sent("answerCallbackQuery")[-1]["text"] == "This is no longer waiting."


async def test_send_now_and_another_chat_cannot_press(tg, llm):
    SENT.clear()
    tg.app.registry.register(Mail())
    tg.app.config.tools.approvals.undo_seconds = 30
    await tg.pair(42)
    await tg.pair(43)
    llm.replies = [[SEND], "Sent."]
    tg.ch.dispatch(update(42, "email sam@example.com about lunch"))
    await until(lambda: bool(tg.api.button_messages()))
    msg = tg.api.button_messages()[-1]
    send_now = msg["reply_markup"]["inline_keyboard"][0][1]["callback_data"]
    tg.ch.dispatch(callback(43, msg["_id"], send_now))
    await until(lambda: bool(tg.api.sent("answerCallbackQuery")))
    assert "wasn't sent to this chat" in tg.api.sent("answerCallbackQuery")[-1]["text"] and SENT == []
    tg.ch.dispatch(callback(42, msg["_id"], send_now))
    await tg.ch.wait_idle()
    assert SENT == ["sam@example.com"]
    assert tg.api.screen()[-1] == "Sent."


async def test_approval_message_shows_the_preview_not_raw_json(tg, llm):
    SENT.clear()
    tg.app.registry.register(Mail())
    tg.app.config.tools.approvals.mode = "always"
    await tg.pair(42)
    llm.replies = [[SEND], "Okay."]
    tg.ch.dispatch(update(42, "email sam@example.com about lunch"))
    await until(lambda: bool(tg.api.button_messages()))
    msg = tg.api.button_messages()[-1]
    assert "Approval needed" in msg["text"] and "Subject: Lunch" in msg["text"] and '"subject"' not in msg["text"]
    deny = msg["reply_markup"]["inline_keyboard"][-1][0]["callback_data"]
    tg.ch.dispatch(callback(42, msg["_id"], deny))
    await tg.ch.wait_idle()
    assert SENT == []


async def test_a_send_that_fails_after_the_window_is_not_called_sent(tg, llm):
    SENT.clear()

    @tool("mail_send_email", risk=Risk.send)
    async def broken(ctx: ToolContext, to: str, subject: str = "", body: str = "") -> dict:
        """Send an email."""
        return {"error": "The mail server said no."}

    class Broken(ToolPlugin):
        id = "mail"
        display_name = "Mail"
        tools = [broken]

    tg.app.registry.register(Broken(), replace=True)
    tg.app.config.tools.approvals.undo_seconds = 1  # the window runs out on its own
    await tg.pair(42)
    llm.replies = [[SEND], "It failed."]
    await tg.say(42, "email sam@example.com about lunch")
    msg = tg.api.button_messages()[-1]
    edits = [p for p in tg.api.sent("editMessageText") if p["message_id"] == msg["_id"]]
    assert any("reported an error" in p["text"] for p in edits)
    assert not any("<b>Sent</b>" in p["text"] for p in edits)


async def test_the_phone_names_a_card_number_and_never_carries_it(tg, llm):
    """The approval message, the undo message and a delivered notification show it masked (#575)."""
    number = "4242 4242 4242 4242"
    warning = "This includes a card number ending 4242. Sentient always asks before sending that."
    args = {"to": "sam@example.com", "subject": "Card", "body": f"My card is {number}"}
    shown = {"title": "Email", "fields": [{"label": "Subject", "value": f"Card {number}"}], "body": args["body"]}
    asked = {"approval_id": "a1", "call_id": "c1", "name": "mail_send", "arguments": args, "risk": "send", "warning": warning}
    await tg.pair(42)
    await tg.ch.send_approval("42", ApprovalRequest(**asked, preview=shown))
    await tg.ch.send_approval("42", ApprovalRequest(**asked))  # no preview: the raw arguments
    await tg.ch.send_undo("42", UndoWindow(undo_id="u1", call_id="c1", name="mail_send", seconds=5, until="", preview=shown))
    await tg.app.channels.deliver_notification({
        "id": "n1", "kind": "approval", "title": "Pay", "message": f"Use {number}", "payload": {"approval_id": "a2"}})
    question = {"run_id": "r1", "event": "question", "question": "Which card?", "options": [number, "None"]}
    await tg.app.channels.deliver_notification({"id": "n2", "kind": "task", "title": "Pay", "message": "", "payload": question})
    buttons = json.dumps(tg.api.button_messages()[-1]["reply_markup"])
    assert "card number ending 4242" in buttons and number not in buttons
    texts = [p["text"] for p in tg.api.sent("sendMessage")][-5:-1]
    assert all("card number ending 4242" in t and number not in t for t in texts), texts
    assert "This includes a card number" in texts[0] and "This includes a card number" in texts[1]
