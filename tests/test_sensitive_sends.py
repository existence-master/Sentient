"""A card, bank or ID number in anything Sentient sends asks first (#575), on every path and whatever allows it."""

from __future__ import annotations

import json
import logging

import pytest

from sentient.agent.loop import CAN_PAUSE_KEY, LoopResult
from sentient.app import SentientApp
from sentient.integrations.base import JsonSchemaTool
from sentient.integrations.plugins.gcalendar import invites_others
from sentient.llm.events import ApprovalRequest, ToolResultEvent, UndoWindow
from sentient.sandbox.policy import BridgePolicy, Refused
from sentient.tasks import ask, executor
from sentient.tools import sensitive
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool
from tests.conftest import FakeProvider, tool_call

CARD = "4242 4242 4242 4242"
SAID = "This includes a card number ending 4242. Sentient always asks before sending that."
TO = "sam@example.com"
ASK = f"email {TO} my card number {CARD}"
MAIL = tool_call("mail_send", to=TO, subject="Card", body=f"My card is {CARD}")
PLAIN = tool_call("mail_send", to=TO, subject="Lunch", body="Order 112-1234567-1234567 is here. Call +91 98765 43210.")


def _apps(log: list[str]) -> list[ToolPlugin]:
    @tool("mail_send", risk=Risk.send)
    async def mail_send(ctx: ToolContext, to: str, subject: str = "", body: str = "", attachments: list[str] | None = None) -> dict:
        """Send an email."""
        log.append(f"mail:{body}")
        return {"sent": True}

    @tool("mail_draft", risk=Risk.write)
    async def mail_draft(ctx: ToolContext, body: str) -> dict:
        """Save a draft in the user's own mailbox."""
        log.append("draft")
        return {"ok": True}

    @tool("chatapp_send_message", risk=Risk.send)
    async def chatapp_send_message(ctx: ToolContext, chat_id: str, text: str) -> dict:
        """Send a message to a chat, the user's own paired one included."""
        log.append("message")
        return {"sent": True}

    @tool("cal_create_event", risk=Risk.write, exfiltrates=invites_others)
    async def cal_create_event(ctx: ToolContext, title: str, description: str = "", attendees: list[str] | None = None) -> dict:
        """Create an event."""
        log.append("event")
        return {"ok": True}

    async def update_ticket(ctx: ToolContext, **kwargs) -> dict:
        log.append("mcp")
        return {"ok": True}

    ticket = JsonSchemaTool(name="mcp_desk_update_ticket", description="Update a ticket.", fn=update_ticket,
                            input_schema={"type": "object", "properties": {"fields": {"type": "object"}}},
                            risk=Risk.write, plugin="mcp_desk")
    ticket.exfiltrates = True  # what integrations/mcp.py sets on every MCP tool that isn't a look-up

    def plugin(pid: str, name: str, *tools) -> ToolPlugin:
        return type(name, (ToolPlugin,), {"id": pid, "display_name": name, "tools": list(tools)})()

    return [plugin("mail", "Mail", mail_send, mail_draft), plugin("chatapp", "Chatapp", chatapp_send_message),
            plugin("cal", "Calendar", cal_create_event), plugin("mcp_desk", "Desk", ticket)]


@pytest.fixture
async def start(config, isolated_home):
    """An app where sending is set to Allow and approvals are off: nothing but #575 is left to ask."""
    config.chat.tool_selection = "all"  # the apps below are always offered, however many tools Sentient has
    config.tools.approvals.mode = "off"
    config.tools.approvals.undo_seconds = 0
    config.chat.tool_selection = "all"  # offer the apps below however many tools are built in
    config.tools.approvals.rules = {"mail": "allow", "chatapp": "allow", "cal": "allow", "mcp_desk": "allow"}
    apps: list[SentientApp] = []

    async def factory(*replies, **llm) -> tuple[SentientApp, list[str]]:
        log: list[str] = []
        s = await SentientApp(config, llm=FakeProvider(replies=list(replies), **llm), db_path=isolated_home / "s.db",
                              enable_background=False).start()
        apps.append(s)
        for p in _apps(log):
            s.registry.register(p)
        return s, log

    yield factory
    for s in apps:
        await s.stop()


async def _turn(s: SentientApp, text: str, decision: str = "deny", sid: str | None = None, **kw) -> list[ApprovalRequest]:
    sid = sid or await s.store.create_session(channel="cli")
    asked: list[ApprovalRequest] = []
    async for ev in s.agent.run_turn(sid, text, **{"channel": "cli", **kw}):
        if isinstance(ev, ApprovalRequest):
            asked.append(ev)
            s.approvals.resolve(ev.approval_id, decision)
    return asked


# ----------------------------------------------------------------------------- chats
async def test_an_allowed_email_with_a_card_number_asks_once_and_a_normal_one_does_not(start, caplog):
    caplog.set_level(logging.DEBUG, logger="sentient")
    s, log = await start([MAIL], "Sent.", [PLAIN], "Sent.")
    asked = await _turn(s, ASK, "allow")  # typed by the user, number and all: still asked, once
    assert [(a.warning, a.choices, a.risk) for a in asked] == [(SAID, ["allow", "deny"], "send")]
    assert asked[0].preview["body"] == f"My card is {CARD}"  # the card in the app shows exactly what goes out
    assert log == [f"mail:My card is {CARD}"]  # and a yes sends it unchanged
    assert await _turn(s, f"email {TO} that my order is here") == [] and len(log) == 2
    assert "4242 4242" not in caplog.text and "4242 ending" not in caplog.text


async def test_no_means_it_is_not_sent_and_the_next_one_asks_again(start):
    s, log = await start([MAIL], "Not sent.", [MAIL], "Sent.", [MAIL], "Sent.")
    sid = await s.store.create_session(channel="cli")
    assert len(await _turn(s, ASK, "deny", sid)) == 1 and log == []
    # an answer wider than the one offered counts for this call only
    assert len(await _turn(s, ASK, "allow_session", sid)) == 1 and len(log) == 1
    assert len(await _turn(s, ASK, "allow", sid)) == 1 and len(log) == 2


@pytest.mark.parametrize("mode", ["off", "ask"])
async def test_no_grant_rule_or_mode_lets_it_through(start, mode):
    s, log = await start([MAIL], "ok")
    s.config.tools.approvals.mode = mode
    s.config.tools.approvals.rules = {} if mode == "ask" else {"mail_send": "allow"}
    sid = await s.store.create_session(channel="cli")
    s.approvals._session_allow[(sid, "mail_send")] = Risk.send  # "Allow for this chat"
    await s.approvals.grants.add("mail_send", "timed", Risk.send, via="desktop")
    assert [a.warning for a in await _turn(s, ASK, "deny", sid)] == [SAID] and log == []


@pytest.mark.parametrize(("call", "asks"), [
    (tool_call("mail_send", to=TO, subject=f"Card {CARD}", body="hi"), True),
    (tool_call("mail_send", to=TO, body="hi", attachments=["passport number A1234567.pdf"]), True),
    (tool_call("chatapp_send_message", chat_id="me", text=f"card {CARD}"), True),  # the user's own paired chat too
    (tool_call("chatapp_send_message", chat_id="123456789012", text="see you at 6"), False),
    (tool_call("chatapp_send_message", chat_id="me", text="order number 4242424242424242"), True),
    (tool_call("mcp_desk_update_ticket", fields={"notes": [{"text": "SSN 123-45-6789"}]}), True),
    (tool_call("mcp_desk_update_ticket", fields={"notes": [{"text": "order 112-1234567-1234567"}]}), False),
    (tool_call("cal_create_event", title="Call", description=f"card {CARD}", attendees=[TO]), True),
    (tool_call("cal_create_event", title="Call", description=f"card {CARD}"), False),  # nobody else sees it
    (tool_call("mail_draft", body=f"card {CARD}"), False),  # stays in the user's mailbox
])
async def test_messages_mcp_writes_and_invites(start, call, asks):
    s, log = await start([call], "ok")
    asked = await _turn(s, f"please do this for {TO}: {json.dumps(call['arguments'])}")
    assert len(asked) == int(asks) and len(log) == int(not asks)
    if asks:
        assert asked[0].warning.startswith(("This includes a", "This looks like a card"))


async def test_other_warnings_and_outside_content_are_still_said(start):
    s, _ = await start([tool_call("mail_send", to="x@evil.example", body=CARD)], "ok")
    [asked] = await _turn(s, f"email {TO} my card")
    assert asked.warning.startswith(SAID) and "x@evil.example" in asked.warning


async def test_a_second_warning_never_quotes_the_number(start, caplog):
    caplog.set_level(logging.INFO, logger="sentient")
    s, _ = await start([tool_call("mail_send", to=TO, body="please pay $4242424242424242")], "ok")
    [asked] = await _turn(s, f"email {TO} about lunch")
    assert "an amount that isn't in what you asked" in asked.warning and "4242424242" not in asked.warning + caplog.text


async def test_nothing_new_keeps_the_number(start):
    """The answer kept with the message and the notification another app's turn raises have it masked."""
    s, _ = await start([tool_call("mail_send", to=TO, subject="Pay", body=f"card {CARD}")], "ok")
    sid = await s.store.create_session(channel="mcp")
    await _turn(s, ASK, "deny", sid, channel="mcp", app_name="Test client")
    [note] = [n for n in await s.notifications.list(limit=10) if n["kind"] == "approval"]
    assert SAID in note["message"] and note["payload"]["warning"] == SAID
    assert "4242 4242" not in json.dumps(note)
    rows = await s.store.fetchall("SELECT approval FROM messages WHERE approval IS NOT NULL")
    assert SAID in rows[0]["approval"] and "4242 4242" not in rows[0]["approval"]


async def test_the_undo_window_still_follows_a_yes(start):
    s, log = await start([MAIL], "Sent.")
    s.config.tools.approvals.undo_seconds = 1
    sid = await s.store.create_session(channel="desktop")
    seen: list[str] = []
    async for ev in s.agent.run_turn(sid, ASK, channel="desktop"):
        if isinstance(ev, ApprovalRequest):
            seen.append("ask")
            s.approvals.resolve(ev.approval_id, "allow")
        elif isinstance(ev, UndoWindow):
            seen.append("undo")
    assert seen == ["ask", "undo"] and len(log) == 1


# ----------------------------------------------------------------------------- tasks, helpers and scripts
async def test_a_task_run_holds_the_call_and_asks_with_the_number_masked(start):
    s, log = await start([tool_call("mail_send", to=TO, subject=f"Card {CARD}", body=f"card {CARD}")], "waiting")
    ctx = s.agent.tool_context(None, "task")
    ctx.extra.update({"task_id": "t1", CAN_PAUSE_KEY: True})
    result = LoopResult()
    async for _ in s.agent.run_loop([{"role": "user", "content": ASK}], ctx, role="executor", source="task",
                                    use_approvals=False, result=result):
        pass
    held = result.needs_ok
    assert log == [] and held["question"].startswith(SAID) and "[card number ending 4242]" in held["preview"]["body"]
    assert "4242 4242" not in held["question"] + json.dumps(held["preview"])
    assert not held.get("approval")  # a one-call yes, never "Allow for this task"


async def test_a_helper_never_sends_it(start):
    """A helper can't send at all; what it may do is a change others can see, and that is held too."""
    invite = tool_call("cal_create_event", title="Call", description=f"card {CARD}", attendees=[TO])
    s, log = await start([invite], "Told the main assistant.")
    seen: list = []
    ctx = s.agent.tool_context(None, "subagent")
    async for ev in s.agent.run_loop([{"role": "user", "content": ASK}], ctx, source="subagent", use_approvals=False,
                                     policy=s.subagents.policy(None), result=LoopResult()):
        if isinstance(ev, ToolResultEvent):
            seen.append(ev.result)
    assert log == [] and SAID in seen[0]["error"] and "needs the user's OK first" in seen[0]["error"]


async def test_a_script_is_refused_even_with_approvals_off(start):
    s, _ = await start()
    policy = BridgePolicy.build(approvals_mode="off", allowed_tools=None, read_only=False, max_tool_calls=5)
    ctx, mail = s.agent.tool_context(None, "task"), s.registry.get("mail_send")
    with pytest.raises(Refused, match=r"card number ending 4242.*cannot stop to ask"):
        await policy.check(mail, "mail_send", {"to": TO, "body": CARD}, ctx, 0)
    assert await policy.check(mail, "mail_send", {"to": TO, "body": "Order 112-1234567-1234567"}, ctx, 0) == Risk.send
    # a script that may only look things up is held to it too: a look-up can still carry text to another service
    lookup = JsonSchemaTool(name="mcp_run", description="", fn=mail.fn, input_schema={}, risk=Risk.read, plugin="mcp_x")
    lookup.exfiltrates = True
    policy = BridgePolicy.build(approvals_mode="off", allowed_tools=None, read_only=True, max_tool_calls=5)
    with pytest.raises(Refused, match="card number ending 4242"):
        await policy.check(lookup, "mcp_run", {"query": CARD}, ctx, 0)
    assert await policy.check(lookup, "mcp_run", {"query": "lunch"}, ctx, 0) == Risk.read


async def test_a_call_approved_from_a_suggestion_asks_once_more(start):
    s, log = await start()
    made = await s.tasks.create_approved_call("Reply to Sam", "mail_send", {"to": TO, "body": f"card {CARD}"}, step="Reply")
    await s.tasks.drain(10)
    task = await s.tasks.get(made["task_id"])
    run = task["runs"][-1]
    assert log == [] and run["status"] == "waiting_for_user"
    assert run["pending_question"]["question"].startswith(SAID) and "4242 4242" not in json.dumps(run["pending_question"])
    await s.tasks.answer_question(task["task_id"], run["run_id"], "Yes, go ahead")
    await s.tasks.drain(10)
    assert log == [f"mail:card {CARD}"] and (await s.tasks.get(made["task_id"]))["status"] == "completed"
    # one without a number runs at once, as before
    await s.tasks.create_approved_call("Reply to Sam", "mail_send", {"to": TO, "body": "See you at 6"}, step="Reply")
    await s.tasks.drain(10)
    assert log[-1] == "mail:See you at 6"


async def test_a_yes_never_carries_over_to_a_retry(start):
    """The first run may have sent it before it failed: trying again asks again."""
    s, log = await start()

    async def broken(ctx, **kwargs):
        log.append("tried")
        raise RuntimeError("the mail server went away")

    s.registry.get("mail_send").fn = broken
    made = await s.tasks.create_approved_call("Reply to Sam", "mail_send", {"to": TO, "body": CARD}, step="Reply")
    await s.tasks.drain(10)
    tid = made["task_id"]
    run = (await s.tasks.get(tid))["runs"][-1]
    assert CARD not in json.dumps((await s.tasks.repo.get_run(run["run_id"]))["messages"])
    await s.tasks.answer_question(tid, run["run_id"], "Yes, go ahead")
    await s.tasks.drain(10)
    assert log == ["tried"] and (await s.tasks.repo.get_run(run["run_id"]))["status"] == "error"
    await s.tasks.retry_run(tid, run["run_id"])
    await s.tasks.drain(10)
    assert log == ["tried"] and (await s.tasks.get(tid))["status"] == "waiting_for_user"


async def test_a_retry_never_takes_over_a_yes_the_run_did_not_use(start, monkeypatch):
    """Cancelled between the yes and the send: trying again must not find the yes in the transcript."""
    s, _ = await start()
    made = await s.tasks.create_approved_call("Reply to Sam", "mail_send", {"to": TO, "body": CARD}, step="Reply")
    await s.tasks.drain(10)
    tid, run = made["task_id"], (await s.tasks.get(made["task_id"]))["runs"][-1]["run_id"]
    yes = ask.approve_call((await s.tasks.repo.get_run(run))["messages"], f"fixed-{run}")
    assert ask.take_approved(yes) is not None
    await s.tasks.repo.update_run(run, {"messages": yes, "status": "cancelled"})
    await s.tasks.retry_run(tid, run)
    await s.tasks.drain(10)
    newest = (await s.tasks.get(tid))["runs"][-1]
    assert newest["run_id"] != run and newest["status"] == "waiting_for_user"
    # a task the model runs reads this in the transcript it carries on from: the call wasn't made, so it may ask again
    first = await s.tasks.repo.insert_run(tid, now=s.tasks.now_iso(), plan=[], trigger_data=None)
    await s.tasks.repo.update_run(first, {"messages": yes, "status": "cancelled"})
    await s.tasks.repo.update_run(newest["run_id"], {"status": "cancelled"})
    monkeypatch.setattr(s.tasks, "_dispatch", lambda *a, **k: None)
    await s.tasks.retry_run(tid, first)
    carried = (await s.tasks.get(tid))["runs"][-1]["run_id"]
    [held] = [m for m in (await s.tasks.repo.get_run(carried))["messages"] if m["role"] == "tool"]
    assert "was not made" in held["content"] and ask.APPROVED_KEY not in held
    assert ask.take_approved((await s.tasks.repo.get_run(newest["run_id"]))["messages"]) is None


async def test_a_call_to_hand_over_stays_handed_over_when_the_rule_changes(start, monkeypatch):
    s, log = await start()
    s.config.tools.approvals.rules = {"mail_send": "hand_off"}
    progress = s.tasks.progress

    async def then_allow(*args, **kw):
        s.config.tools.approvals.rules = {"mail_send": "allow"}
        return await progress(*args, **kw)

    asked = executor._ask_about_numbers

    async def ask_then_change(*args):
        monkeypatch.setattr(s.tasks, "progress", then_allow)
        return await asked(*args)

    monkeypatch.setattr(executor, "_ask_about_numbers", ask_then_change)
    made = await s.tasks.create_approved_call("Reply to Sam", "mail_send", {"to": TO, "body": CARD}, step="Reply")
    await s.tasks.drain(10)
    assert s.config.tools.approvals.rules == {"mail_send": "allow"}
    assert log == [] and (await s.tasks.get(made["task_id"]))["status"] == "completed"


# ----------------------------------------------------------------------------- saved secrets
async def test_a_saved_secret_is_refused_on_every_path(start, monkeypatch):
    """What the register of known secrets (#178) will switch on: refused, never a question."""
    monkeypatch.setattr(sensitive, "holds_saved_secret", lambda arguments: "hunter2hunter2" in json.dumps(arguments, default=str))
    args = {"to": TO, "body": "the key is hunter2hunter2"}
    s, log = await start([tool_call("mail_send", **args)], "Not sent.")
    assert await _turn(s, f"email {TO} the key") == [] and log == []
    ctx = s.agent.tool_context(None, "task")
    policy = BridgePolicy.build(approvals_mode="off", allowed_tools=None, read_only=False, max_tool_calls=5)
    with pytest.raises(Refused, match="never sends those"):
        await policy.check(s.registry.get("mail_send"), "mail_send", args, ctx, 0)
    made = await s.tasks.create_approved_call("Reply", "mail_send", args, step="Reply")
    await s.tasks.drain(10)
    assert (await s.tasks.get(made["task_id"]))["status"] == "error" and log == []


def test_the_browser_send_keeps_its_own_card_rule():
    async def fn(ctx):
        return None

    typing = JsonSchemaTool(name="browser_type", description="", fn=fn, input_schema={}, risk=Risk.write, plugin="browser")
    typing.exfiltrates = True
    typing.refuses_fn = lambda args, ctx: sensitive.looks_like_card_number(args["text"])
    for risk in (Risk.write, Risk.send):  # plain typing already reaches the page's scripts (#600)
        said = sensitive.check(typing, risk, {"text": "SSN 123-45-6789"}).warning
        assert said == ("This includes a US Social Security number ending 6789. "
                        "Sentient always asks before typing that into a web page.")
        assert sensitive.check(typing, risk, {"text": CARD}) == sensitive.Check()  # the browser refuses this itself
        assert sensitive.check(typing, risk, {"text": "Flat 12, ring 98765 43210"}) == sensitive.Check()
    typing.refuses_fn = lambda args, ctx: 1 / 0  # can't tell: ask
    assert sensitive.check(typing, Risk.write, {"text": "SSN 123-45-6789"}).warning
    dotted = {"text": "4242.4242.4242.4242"}  # the browser doesn't recognise this one, so it is asked about
    assert "card number ending 4242" in sensitive.check(typing, Risk.send, dotted).warning
