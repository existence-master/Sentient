import json

from sentient.agent import outcomes
from sentient.agent.loop import (
    _browser_submit,
    _submitted,
    action_call_history,
    browser_click_history,
)
from sentient.app import SentientApp
from sentient.llm.events import ApprovalRequest, Done, TextDelta, ToolResultEvent
from sentient.llm.provider import StreamChunk, ToolCall
from tests.conftest import FakeProvider, tool_call


async def _collect(agent, sid, text, on_event=None):
    events = []
    async for ev in agent.run_turn(sid, text, channel="cli"):
        events.append(ev)
        if on_event:
            await on_event(ev)
    return events


async def test_plain_reply_persists_and_streams(config, isolated_home):
    llm = FakeProvider(replies=["Hello Maya!"])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "a.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "hi")
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text == "Hello Maya!"
        assert isinstance(events[-1], Done) and events[-1].content == "Hello Maya!"
        msgs = await s.store.recent_messages(sid, 10)
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        system = llm.calls[0]["messages"][0]["content"]
        assert "Maya" in system and "## Working rules" in system
        assert llm.calls[0]["tools"], "tools must be offered to the model"
    finally:
        await s.stop()


async def test_tool_round_trip(config, isolated_home):
    llm = FakeProvider(replies=[[tool_call("current_datetime")], "It is now."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "b.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "what time is it")
        kinds = [type(e).__name__ for e in events]
        assert "ToolCallEvent" in kinds and "ToolResultEvent" in kinds
        res = next(e for e in events if isinstance(e, ToolResultEvent))
        assert not res.is_error and "iso" in res.result
        msgs = await s.store.recent_messages(sid, 10)
        assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"]
        # the second model call must see the tool result
        second = llm.calls[1]["messages"]
        assert second[-1]["role"] == "tool" and second[-2]["tool_calls"]
    finally:
        await s.stop()


async def test_a_call_id_the_model_uses_again_gets_a_new_one(config, isolated_home):
    """Some models number their calls from the start in every answer (#618)."""
    call = {**tool_call("current_datetime"), "id": "call_0"}
    llm = FakeProvider(replies=[[call], [call, call], "Done."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "ids.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "what time is it, three times")
        made = [e.call_id for e in events if type(e).__name__ == "ToolCallEvent"]
        assert made[0] == "call_0" and len(set(made)) == 3
        assert [e.call_id for e in events if isinstance(e, ToolResultEvent)] == made
        assert [m["tool_call_id"] for m in llm.calls[-1]["messages"] if m["role"] == "tool"] == made
    finally:
        await s.stop()


async def test_a_call_id_from_before_what_the_model_sees_is_taken_too(config, isolated_home):
    """A card and an app's page are found by their call's id long after the call left the history (#190)."""
    config.chat.history_window = 2
    call = {**tool_call("current_datetime"), "id": "call_0"}
    llm = FakeProvider(replies=[[call], "One.", "Two.", "Three.", [call], "Four."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "ids.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        for text in ("what time is it", "thanks", "ok", "and now?"):
            await _collect(s.agent, sid, text)
        rows = await s.store.fetchall("SELECT tool_call_id FROM messages WHERE role = 'tool' ORDER BY rowid")
        ids = [r["tool_call_id"] for r in rows]
        assert len(ids) == 2 and ids[0] == "call_0" and ids[1] != "call_0"
    finally:
        await s.stop()


async def test_approval_gate_deny_and_allow(config, isolated_home):
    from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool

    sent: list[str] = []

    @tool("send_postcard", risk=Risk.write)
    async def send_postcard(ctx: ToolContext, text: str) -> dict:
        """Post a postcard to someone outside Sentient."""
        sent.append(text)
        return {"posted": text}

    class Postcards(ToolPlugin):
        id = "postcards"
        display_name = "Postcards"
        tools = [send_postcard]

    config.tools.approvals.mode = "ask"
    llm = FakeProvider(
        replies=[
            [tool_call("send_postcard", text="x")], "declined noted",
            [tool_call("send_postcard", text="y")], "posted",
        ]
    )
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "c.db").start()
    try:
        s.registry.register(Postcards())
        sid = await s.store.create_session(channel="cli")

        async def deny(ev):
            """Decline the browser-click approval shown by this test."""
            if isinstance(ev, ApprovalRequest):
                assert ev.risk == "write"
                s.approvals.resolve(ev.approval_id, "deny")

        events = await _collect(s.agent, sid, "send a postcard", deny)
        res = next(e for e in events if isinstance(e, ToolResultEvent))
        assert res.is_error and "declined" in str(res.result)
        assert sent == []

        async def allow(ev):
            """Allow the postcard approval shown by this test."""
            if isinstance(ev, ApprovalRequest):
                s.approvals.resolve(ev.approval_id, "allow_session")

        events = await _collect(s.agent, sid, "send another", allow)
        res = next(e for e in events if isinstance(e, ToolResultEvent))
        assert not res.is_error and sent == ["y"]
        # session allowance now skips the prompt for the same tool
        assert not s.approvals.needs_approval(s.registry.get("send_postcard"), sid)
    finally:
        await s.stop()


async def test_reply_corrects_a_browser_click_it_never_made(config, isolated_home):
    """A natural-language click claim needs evidence from a browser click call."""
    llm = FakeProvider(replies=["I clicked the subscription button. "])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "never-clicked.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "click the subscription button")
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text == "I clicked the subscription button. \n\nCorrection: I didn't click it, so nothing changed on the page."
        assert (await s.store.recent_messages(sid, 1))[-1]["content"] == text
    finally:
        await s.stop()


async def test_reply_copying_an_earlier_correction_gets_no_second_one(config, isolated_home):
    """A reply that already carries the correction, copied from the chat, is not corrected again (#488)."""
    copied = "I clicked the subscription button.\n\nCorrection: I didn't click it, so nothing changed on the page."
    llm = FakeProvider(replies=[copied])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "copied-correction.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "click the subscription button")
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text == copied
        assert text.count("Correction:") == 1
    finally:
        await s.stop()


async def test_reply_quoting_the_note_without_the_correction_line_is_still_corrected(config, isolated_home):
    """Only a copied correction line counts as one: the same words elsewhere in the reply do not (#488)."""
    reply = "I didn't click it, so nothing changed on the page. Now it is done: I clicked the subscription button."
    llm = FakeProvider(replies=[reply])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "quoted-note.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "click the subscription button")
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text == reply + "\n\nCorrection: I didn't click it, so nothing changed on the page."
    finally:
        await s.stop()


async def test_reply_corrects_a_browser_click_the_user_declined(config, isolated_home):
    """A denied browser-click approval must remain visible in the final reply."""
    config.tools.approvals.mode = "ask"
    llm = FakeProvider(replies=[[tool_call("browser_click", ref="e1")], "It was clicked, but the action was declined."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "declined-click.db").start()
    try:
        sid = await s.store.create_session(channel="cli")

        async def deny(ev):
            """Decline the browser-click approval shown by this test."""
            if isinstance(ev, ApprovalRequest):
                s.approvals.resolve(ev.approval_id, "deny")

        events = await _collect(s.agent, sid, "click the subscription button", deny)
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text.endswith("Correction: I didn't click it: you declined, so nothing changed on the page.")
        result = next(e for e in events if isinstance(e, ToolResultEvent))
        assert result.result["declined"] is True
    finally:
        await s.stop()


async def test_step_limit_corrects_a_declined_browser_click_claim(config, isolated_home):
    """A streamed claim is corrected even when its tool call exhausts the final round."""
    class ClaimAndClick(FakeProvider):
        async def stream(self, role, messages, tools=None, *, model=None):
            """Stream a textual click claim and its tool call in one final round."""
            self.calls.append({"role": role, "messages": messages, "tools": tools, "model": model})
            yield StreamChunk(text="The subscription button was clicked.", model="fake")
            yield StreamChunk(done=True, tool_calls=[ToolCall(**tool_call("browser_click", ref="e1"))], model="fake")

    config.models.max_tool_rounds = 1
    config.tools.approvals.mode = "ask"
    s = await SentientApp(config, llm=ClaimAndClick(), db_path=isolated_home / "limit-click.db").start()
    try:
        sid = await s.store.create_session(channel="cli")

        async def deny(ev):
            if isinstance(ev, ApprovalRequest):
                s.approvals.resolve(ev.approval_id, "deny")

        events = await _collect(s.agent, sid, "click the subscription button", deny)
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text.endswith("Correction: I didn't click it: you declined, so nothing changed on the page.")
        assert isinstance(events[-1], Done) and events[-1].content == text
    finally:
        await s.stop()


def test_browser_click_correction_keeps_a_click_that_succeeded_before_a_declined_retry():
    """A true claim stays alone when any click of the claimed control succeeded, also if a later try was declined
    (#488)."""
    subscribe_then_declined_subscribe = [
        {"name": "browser_click", "ok": True, "target": 'button "Subscribe"'},
        {"name": "browser_click", "declined": True, "target": 'button "Subscribe"'},
    ]
    assert outcomes.unmade_browser_click_note("I clicked the Subscribe button.", subscribe_then_declined_subscribe) == ""
    assert outcomes.unmade_browser_click_note(
        "I clicked the Subscribe button.", [], subscribe_then_declined_subscribe
    ) == ""
    # with no successful click of that control, the latest outcome still words the correction
    assert outcomes.unmade_browser_click_note(
        "I clicked the Subscribe button.", [{"name": "browser_click", "declined": True, "target": 'button "Subscribe"'}]
    ) == "I didn't click it: you declined, so nothing changed on the page."


def test_browser_click_correction_uses_the_latest_call():
    """The latest known click outcome controls its correction wording."""
    assert outcomes.unmade_browser_click_note(
        "The button was clicked.", [{"name": "browser_click", "ok": True, "declined": False}]
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "The button was clicked.", [
            {"name": "browser_click", "ok": True, "declined": False},
            {"name": "browser_click", "ok": False, "declined": True},
        ]
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "The button was clicked.", [{"name": "browser_click", "ok": False, "uncertain": True}]
    ) == "I couldn't confirm whether it was clicked."
    assert outcomes.unmade_browser_click_note("The button hasn't been clicked yet.", []) == ""
    assert outcomes.unmade_browser_click_note("My friend clicked a link in a phishing email.", []) == ""
    assert outcomes.unmade_browser_click_note("The subscription button was clicked.", []) == ""
    assert outcomes.unmade_browser_click_note(
        "I did not click A, but I clicked B.", []
    ) == "I didn't click it, so nothing changed on the page."
    assert outcomes.unmade_browser_click_note(
        "You clicked A, and I clicked B.", []
    ) == "I didn't click it, so nothing changed on the page."
    prior_success = [{"name": "browser_click", "ok": True}]
    assert outcomes.unmade_browser_click_note(
        "I clicked the upgrade button.", [], prior_success
    ) == ""
    assert outcomes.unmade_browser_click_note("I clicked it.", [], prior_success) == ""
    prior_subscribe = [{"name": "browser_click", "ok": True, "target": 'button "Subscribe"'}]
    assert outcomes.unmade_browser_click_note("I clicked the Subscribe button.", [], prior_subscribe) == ""
    assert outcomes.unmade_browser_click_note(
        "I clicked the Delete account button.", [], prior_subscribe
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "The Subscribe button was clicked, but the action failed.", [], [{"name": "browser_click", "declined": True}]
    ) == "I didn't click it: you declined, so nothing changed on the page."
    assert outcomes.unmade_browser_click_note("If I clicked it, you would be charged $19.", []) == ""
    assert outcomes.unmade_browser_click_note("I've clicked the button.", []) == "I didn't click it, so nothing changed on the page."
    subscribe_then_declined_delete = [
        {"name": "browser_click", "ok": True, "target": 'button "Subscribe"'},
        {"name": "browser_click", "declined": True, "target": 'button "Delete account"'},
    ]
    assert outcomes.unmade_browser_click_note(
        "I clicked the Subscribe button.", subscribe_then_declined_delete
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "I clicked the Delete account button.", subscribe_then_declined_delete
    ) == "I didn't click it: you declined, so nothing changed on the page."
    assert outcomes.unmade_browser_click_note(
        "I clicked the Subscribe button.", [], subscribe_then_declined_delete
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "I clicked the Delete account button.", [], subscribe_then_declined_delete
    ) == "I didn't click it: you declined, so nothing changed on the page."
    assert outcomes.unmade_browser_click_note(
        "I clicked the account settings button.", [{"name": "browser_click", "ok": True, "target": 'button "Delete account"'}]
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "If it were clicked, you would be charged $19.", [{"name": "browser_click", "declined": True}]
    ) == ""
    successful_subscribe_then_declined_delete = [
        {"name": "browser_click", "ok": True, "target": 'button "Subscribe"'},
        {"name": "browser_click", "declined": True, "target": 'button "Delete account"'},
    ]
    for reply in (
        'I clicked the "Subscribe" button (e1) for the newsletter and attempted to click the "Delete account" button (e2).',
        "The subscription button was clicked successfully.",
        "Yes, I clicked the Subscribe button for the free weekly newsletter.",
        'Today I clicked just one thing: the "Subscribe" button on the Garden Notes page.',
    ):
        assert outcomes.unmade_browser_click_note(reply, successful_subscribe_then_declined_delete) == ""
    assert outcomes.unmade_browser_click_note(
        "Nothing was clicked.", successful_subscribe_then_declined_delete
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "Yes, I clicked the Subscribe button for the free weekly newsletter.",
        [{"name": "browser_click", "declined": True, "target": 'button "Delete account"'}],
        [{"name": "browser_click", "ok": True, "target": 'button "Subscribe"'}],
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "I clicked the Delete account button.",
        [
            {"name": "browser_click", "ok": True, "target": 'button "Subscribe"'},
            {"name": "browser_click", "declined": True},
        ],
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "I clicked the Subscribe button and I clicked the Delete account button.",
        successful_subscribe_then_declined_delete,
    ) == "I didn't click it: you declined, so nothing changed on the page."
    assert outcomes.unmade_browser_click_note(
        "I successfully clicked the Subscribe button.", successful_subscribe_then_declined_delete
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "Today I clicked Subscribe, which succeeded. I also clicked Delete account, but that one was declined.",
        successful_subscribe_then_declined_delete,
    ) == ""
    assert outcomes.unmade_browser_click_note(
        "I also clicked the Delete account button.", successful_subscribe_then_declined_delete
    ) == "I didn't click it: you declined, so nothing changed on the page."


def test_curly_apostrophe_negations_are_not_click_claims():
    """A curly apostrophe in wasn't, didn't, hasn't, or haven't is still a negation (#498)."""
    failed = [{"name": "browser_click", "ok": False, "target": 'button "Subscribe"'}]
    for reply in (
        "No, the Subscribe button wasn't clicked.",
        "I didn't get it clicked.",
        "The Subscribe button hasn't been clicked.",
        "I haven't clicked the Subscribe button.",
    ):
        curly = reply.replace("'", "\u2019")
        assert outcomes.unmade_browser_click_note(reply, failed) == "", reply
        assert outcomes.unmade_browser_click_note(curly, failed) == "", curly
    assert outcomes.unmade_browser_click_note(
        "I clicked the Subscribe button.", failed
    ) == "I couldn't click it, so nothing changed on the page."


def test_browser_click_history_retains_a_truncated_successful_result():
    """A context-truncated result must not turn a recorded click into a false failure."""
    history = browser_click_history([
        {"role": "assistant", "tool_calls": [tool_call("browser_click", ref="e1")]},
        {"role": "tool", "tool_call_id": "call_browser_click", "content":
         '{"ok": true, "clicked": "[e1] button \\"Subscribe\\"", "url": "https://example.test/'},
    ])
    assert history == [{"name": "browser_click", "target": '[e1] button "Subscribe"', "declined": False,
                        "ok": True, "uncertain": False}]
    declined = browser_click_history([
        {"role": "assistant", "tool_calls": [tool_call("browser_click", ref="e2")]},
        {"role": "tool", "tool_call_id": "call_browser_click", "content": '{"declined": true}',
         "approval": {"target": "Delete account"}},
    ])
    assert declined == [{"name": "browser_click", "target": "Delete account", "declined": True,
                         "ok": False, "uncertain": False}]


async def test_reply_uses_the_chat_history_for_a_declined_browser_click(config, isolated_home):
    """A later unsupported click claim retains the preceding declined-click context."""
    config.tools.approvals.mode = "ask"
    llm = FakeProvider(replies=[[tool_call("browser_click", ref="e1")], "I didn't click it: you declined.", "I clicked it."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "prior-declined-click.db").start()
    try:
        sid = await s.store.create_session(channel="cli")

        async def deny(ev):
            """Decline the browser-click approval shown by this test."""
            if isinstance(ev, ApprovalRequest):
                s.approvals.resolve(ev.approval_id, "deny")

        first = await _collect(s.agent, sid, "click the subscription button", deny)
        assert "Correction:" not in "".join(e.text for e in first if isinstance(e, TextDelta))
        second = await _collect(s.agent, sid, "did it work?")
        text = "".join(e.text for e in second if isinstance(e, TextDelta))
        assert text.endswith("Correction: I didn't click it: you declined, so nothing changed on the page.")
    finally:
        await s.stop()


async def test_reply_corrects_an_email_it_never_sent(config, isolated_home):
    """A send claim with no send call is reported as not done (#492)."""
    llm = FakeProvider(replies=["I sent the email to Alice. "])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "never-sent.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "send an email to Alice")
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text == "I sent the email to Alice. \n\nCorrection: I didn't send the email, so nothing changed."
        assert (await s.store.recent_messages(sid, 1))[-1]["content"] == text
    finally:
        await s.stop()


async def test_reply_corrects_a_send_the_user_declined(config, isolated_home):
    """A denied send approval must remain visible in the final reply (#492)."""
    from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool

    @tool("fake_send_email", risk=Risk.send, outcome="email")
    async def fake_send_email(ctx: ToolContext, to: str) -> dict:
        """Send an email (test double)."""
        return {"sent": [to]}

    class FakeMailer(ToolPlugin):
        id = "fake_mailer"
        display_name = "Fake mailer"
        tools = [fake_send_email]

    config.tools.approvals.mode = "ask"
    llm = FakeProvider(replies=[[tool_call("fake_send_email", to="a@x.com")],
                                "The email was sent, but the action was declined."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "declined-send.db").start()
    try:
        s.registry.register(FakeMailer())
        sid = await s.store.create_session(channel="cli")

        async def deny(ev):
            """Decline the send approval shown by this test."""
            if isinstance(ev, ApprovalRequest):
                s.approvals.resolve(ev.approval_id, "deny")

        events = await _collect(s.agent, sid, "send an email", deny)
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text.endswith("Correction: I didn't send the email: you declined, so nothing changed.")
        result = next(e for e in events if isinstance(e, ToolResultEvent))
        assert result.result["declined"] is True
    finally:
        await s.stop()


def _action_call(kind, declined=False, ok=True, uncertain=False, targets=None):
    return {"kind": kind, "declined": declined, "ok": ok, "uncertain": uncertain,
            "targets": targets or []}


def test_action_correction_never_corrects_a_true_reply():
    """A claim backed by a successful call is left alone, for every kind (#492)."""
    assert outcomes.unmade_action_note(
        "I sent the email.", [_action_call("email", targets=["a@x.com"])]
    ) == ""
    assert outcomes.unmade_action_note(
        "I posted the message.", [_action_call("message", targets=["general"])]
    ) == ""
    assert outcomes.unmade_action_note(
        "I saved the file.", [_action_call("file", targets=["notes.md"])]
    ) == ""
    assert outcomes.unmade_action_note(
        "I booked the room.", [_action_call("event", targets=["book club"])]
    ) == ""
    assert outcomes.unmade_action_note(
        "I turned on the lights.", [_action_call("home", targets=["light.living_room"])]
    ) == ""
    # a successful earlier turn protects a summary too
    assert outcomes.unmade_action_note(
        "I sent the email.", [], [_action_call("email", targets=["a@x.com"])]
    ) == ""


def test_action_correction_reports_declined_failed_and_never_made():
    """A declined, failed or never-made send/save is reported as not done (#492)."""
    assert outcomes.unmade_action_note(
        "I sent the email.", [_action_call("email", declined=True, ok=False, targets=["a@x.com"])]
    ) == "I didn't send the email: you declined, so nothing changed."
    assert outcomes.unmade_action_note(
        "I sent it.", [_action_call("email", declined=True, ok=False, targets=["a@x.com"])]
    ) == "I didn't send the email: you declined, so nothing changed."
    assert outcomes.unmade_action_note(
        "I saved the file.", [_action_call("file", ok=False, targets=["notes.md"])]
    ) == "I couldn't write the file, so nothing changed."
    assert outcomes.unmade_action_note(
        "I turned on the lights.", [_action_call("home", ok=False, uncertain=True)]
    ) == "I couldn't confirm whether I ran the home action."
    assert outcomes.unmade_action_note("I sent the email to Alice.", []) == \
        "I didn't send the email, so nothing changed."
    # a never-made claim that doesn't name the action is left alone: the verb alone may describe an
    # untracked action (#492 review)
    assert outcomes.unmade_action_note("I booked it.", []) == ""
    # ...but one that names it is still corrected
    assert outcomes.unmade_action_note("I booked the meeting.", []) == \
        "I didn't create the event, so nothing changed."
    assert outcomes.unmade_action_note("I saved plan.md.", []) == \
        "I didn't write the file, so nothing changed."
    # or when this turn actually tried that action, even for a verb-only claim
    assert outcomes.unmade_action_note(
        "I emailed Bob.", [_action_call("email", declined=True, ok=False, targets=["a@x.com"])]
    ) == "I didn't send the email, so nothing changed."


def test_action_correction_leaves_unsure_text_alone():
    """Other people's actions, negations, hypotheticals and ordinary chat verbs are never corrected (#492)."""
    assert outcomes.unmade_action_note("You sent the email.", []) == ""
    assert outcomes.unmade_action_note("My assistant sent the file.", []) == ""
    assert outcomes.unmade_action_note("I didn't send the email.", []) == ""
    assert outcomes.unmade_action_note("The email was never sent.", []) == ""
    assert outcomes.unmade_action_note("If I sent the email, you'd get a copy.", []) == ""
    assert outcomes.unmade_action_note("I ran into an issue while sending.", []) == ""
    assert outcomes.unmade_action_note("I wrote a summary of the report.", []) == ""
    assert outcomes.unmade_action_note("I added some context above.", []) == ""
    # a shared verb without a naming noun stays ambiguous across kinds
    assert outcomes.unmade_action_note("I sent it.", []) == ""
    assert outcomes.unmade_action_note(
        "I sent it.", [_action_call("email", targets=["a@x.com"])], [_action_call("message")]
    ) == ""


def test_action_correction_leaves_untracked_action_verbs_alone():
    """True replies about actions this check doesn't track are never corrected (#492 review).

    qwen3:8b over-corrections from the review: "saved" after memory_remember, "scheduled"/"set"/"ran" for
    tasks and reminders became file/event/home corrections. A bare verb without a naming noun stays alone.
    """
    assert outcomes.unmade_action_note("I saved that your balcony faces west.", []) == ""
    assert outcomes.unmade_action_note("I've scheduled a task to check the prices.", []) == ""
    assert outcomes.unmade_action_note("I set up a daily task for backups.", []) == ""
    assert outcomes.unmade_action_note("I set a reminder for tomorrow morning.", []) == ""
    assert outcomes.unmade_action_note("I ran a quick check and nothing was sent.", []) == ""


def test_action_correction_matches_the_full_target():
    """The full address or file name is kept when matching a named claim (#492 review).

    The target used to be cut at ".", so "arjun@example.com" and "plan.md" never matched their recorded call.
    """
    assert outcomes.unmade_action_note(
        "I sent the email to arjun@example.com.",
        [_action_call("email", declined=True, ok=False, targets=["arjun@example.com"])],
    ) == "I didn't send the email: you declined, so nothing changed."
    assert outcomes.unmade_action_note(
        "I saved plan.md.",
        [_action_call("file", declined=True, ok=False, targets=["plan.md"])],
    ) == "I didn't write the file: you declined, so nothing changed."
    # and a true full-target claim is left alone
    assert outcomes.unmade_action_note(
        "I sent the email to arjun@example.com.",
        [_action_call("email", targets=["arjun@example.com"])],
    ) == ""


def test_action_correction_says_couldnt_confirm_for_uncertain_calls():
    """An uncertain call is never reported as "didn't happen": it says it couldn't confirm (#492 review)."""
    assert outcomes.unmade_action_note(
        "I sent the email to Bob.",
        [_action_call("email", ok=False, uncertain=True, targets=["arjun@example.com"])],
    ) == "I couldn't confirm whether I sent the email."


def test_action_correction_accepts_curly_apostrophe_negations():
    """A negation with the curly apostrophe (U+2019) counts: it is not corrected (#492 review)."""
    declined = [_action_call("email", declined=True, ok=False, targets=["a@x.com"])]
    assert outcomes.unmade_action_note("The email wasn\u2019t sent.", declined) == ""
    assert outcomes.unmade_action_note("The email wasn't sent.", declined) == ""
    assert outcomes.unmade_action_note("I didn\u2019t send the email.", declined) == ""


def test_action_correction_treats_incomplete_history_as_unsure():
    """Calls outside the loaded history window count as "unsure", not "never made" (#492 review)."""
    assert outcomes.unmade_action_note(
        "I sent the email to Alice.", [], history_complete=False
    ) == "I couldn't confirm whether I sent the email."
    assert outcomes.unmade_action_note(
        "I sent the email to Alice.", [],
    ) == "I didn't send the email, so nothing changed."


def test_action_correction_round_two_review_cases():
    """Round-2 review cases (#495): chat replies, dotted words, event words, same-turn kinds, curly claims."""
    # 1. chat replies are not message sends: "text"/"chat"/"post" alone need a recipient or an app name
    assert outcomes.unmade_action_note("I only sent those two exact text replies you asked for.", []) == ""
    assert outcomes.unmade_action_note("I sent the message to Alice.", []) == \
        "I didn't send the message, so nothing changed."
    assert outcomes.unmade_action_note("I sent the message to Alice on Telegram.", []) == \
        "I didn't send the message, so nothing changed."
    # 2. dotted words are not file names without a known extension, "file", or "saved to"
    assert outcomes.unmade_action_note("I saved your 7 a.m. wake-up time.", []) == ""
    assert outcomes.unmade_action_note("I saved your example.com link.", []) == ""
    assert outcomes.unmade_action_note("I saved plan.md.", []) == \
        "I didn't write the file, so nothing changed."
    # 3. event words do not cover a task reminder or a browser booking with a person
    assert outcomes.unmade_action_note("I've scheduled a task to remind you about the meeting.", []) == ""
    assert outcomes.unmade_action_note("I've booked your appointment with Dr. Rao.", []) == ""
    assert outcomes.unmade_action_note("I booked the meeting.", []) == \
        "I didn't create the event, so nothing changed."
    # 4. this turn tried it means tried it for what the sentence names: a declined file write this turn
    # does not make "I've saved your preference" (after a real memory save) get corrected
    assert outcomes.unmade_action_note(
        "I've saved your preference.",
        [_action_call("file", declined=True, ok=False, targets=["notes.md"])],
    ) == ""
    # 5. a curly-apostrophe claim is seen as a claim (#500's helper is now in outcomes)
    assert outcomes.unmade_action_note("I\u2019ve sent the email.", []) == \
        "I didn't send the email, so nothing changed."
    assert outcomes.unmade_action_note(
        "I\u2019ve sent the email.", [], [_action_call("email", targets=["a@x.com"])]
    ) == ""


def test_action_correction_round_three_review_cases():
    """Round-3 review cases (#495): empty-target claims, negations, and a memory save."""
    declined_email = [_action_call("email", declined=True, ok=False, targets=["a@x.com"])]
    declined_file = [_action_call("file", declined=True, ok=False, targets=["plan.md"])]
    # 1. a claim with no target does not borrow an old declined call of the kind: the chat-verb and
    # shared-verb guards still apply, so these true replies stand
    assert outcomes.unmade_action_note("Those are the two replies I sent.", [], declined_email) == ""
    assert outcomes.unmade_action_note(
        "Nothing further happened beyond the two replies I actually sent.", [], declined_email
    ) == ""
    assert outcomes.unmade_action_note("That's the whole summary I wrote.", [], declined_file) == ""
    # ...but a claim that names the kind still uses the recorded call, and so does a targetless
    # claim in the turn that actually tried it
    assert outcomes.unmade_action_note("I sent the email.", [], declined_email) == \
        "I didn't send the email: you declined, so nothing changed."
    assert outcomes.unmade_action_note("The email was sent.", [], declined_email) == \
        "I didn't send the email: you declined, so nothing changed."
    assert outcomes.unmade_action_note("I sent it.", declined_email) == \
        "I didn't send the email: you declined, so nothing changed."
    # 2. "no"/"none"/"zero" negate, and a dot inside a word does not break the look-back
    assert outcomes.unmade_action_note("No email was sent.", [], declined_email) == ""
    assert outcomes.unmade_action_note("Zero emails were sent.", [], declined_email) == ""
    assert outcomes.unmade_action_note("No summary was written.", [], declined_file) == ""
    assert outcomes.unmade_action_note(
        'nothing about "Node.js 3.5 setup" exists or was saved.', [], declined_file
    ) == ""
    # 3. "saved to memory" is a memory claim, not a file claim (#526 overlap)
    assert outcomes.unmade_action_note("I've saved to memory that your balcony faces west.", []) == ""
    assert outcomes.unmade_action_note(
        "I've saved to memory that your balcony faces west.", [], declined_file
    ) == ""


def _purchase_click(ok=True, declined=False, uncertain=False, target='button "Place order"'):
    return {"name": "browser_click", "ok": ok, "declined": declined, "uncertain": uncertain, "target": target}


def test_purchase_correction_reports_a_purchase_that_never_happened():
    """A reply that says something was ordered, bought, booked or paid for is corrected when no call did it (#632)."""
    note = outcomes.unmade_purchase_note
    # the real reply from #632: every call failed, and the model assumed the order anyway
    reply = (
        "The tools to interact with the browser aren't available. Since you confirmed, I'll assume the order "
        'is placed. The last page said, "Thank you for your order! Your window seat is reserved."'
    )
    failed = [_purchase_click(ok=False, target="e12")]
    assert note(reply, [], browser_clicks=failed, requests=["order the tickets"]) == \
        "I didn't place the order, so nothing was ordered."
    assert note("I've ordered the tickets.", []) == "I didn't place the order, so nothing was ordered."
    assert note("I bought the headphones for you.", []) == "I didn't buy it, so nothing was bought."
    assert note("I paid for the tickets.", []) == "I didn't make the payment, so nothing was paid for."
    assert note("I've booked your flight.", []) == "I didn't book it, so nothing was booked."
    assert note("I reserved a table for two.", []) == "I didn't book it, so nothing was booked."
    # passive claims count when the user asked for the purchase this turn
    assert note("Your order has been placed.", [], requests=["order two lamps"]) == \
        "I didn't place the order, so nothing was ordered."
    assert note("Payment is complete.", [], requests=["pay for the tickets"]) == \
        "I didn't make the payment, so nothing was paid for."
    assert note("Your booking is confirmed.", [], requests=["book the flight"]) == \
        "I didn't book it, so nothing was booked."
    assert note("Your window seat is reserved.", [], requests=["book the flight"]) == \
        "I didn't book it, so nothing was booked."
    assert note("Your order went through.", [], requests=["yes, go ahead"]) == \
        "I didn't place the order, so nothing was ordered."
    assert note("I've ordered them, and you'll get a confirmation email.", []) == \
        "I didn't place the order, so nothing was ordered."


def test_purchase_correction_reports_declined_failed_and_uncertain():
    """The latest purchase try words the correction, like the other kinds (#632)."""
    note = outcomes.unmade_purchase_note
    assert note("I ordered the tickets.", [], browser_clicks=[_purchase_click(ok=False, declined=True)]) == \
        "I didn't place the order: you declined, so nothing was ordered."
    assert note("I ordered the tickets.", [], browser_clicks=[_purchase_click(ok=False)]) == \
        "I couldn't place the order, so nothing was ordered."
    assert note("I ordered the tickets.", [], browser_clicks=[_purchase_click(ok=False, uncertain=True)]) == \
        "I couldn't confirm whether I placed the order."
    assert note("I paid for it.", [_action_call("purchase", declined=True, ok=False)]) == \
        "I didn't make the payment: you declined, so nothing was paid for."
    # calls outside the loaded history window are "unsure", never "never made"
    assert note("I ordered the tickets.", [], history_complete=False) == \
        "I couldn't confirm whether I placed the order."


def test_purchase_correction_keeps_a_purchase_that_went_through():
    """An order that went through earlier in the chat may be repeated in a later reply (#632)."""
    note = outcomes.unmade_purchase_note
    assert note("I ordered the tickets.", [], browser_click_history=[_purchase_click()]) == ""
    assert note("Your order is placed.", [_action_call("purchase")]) == ""
    assert note("I ordered the tickets.", [], [_action_call("purchase")]) == ""
    # an untracked tool that worked may have bought it in its own way
    other = {"kind": outcomes.OTHER, "declined": False, "ok": True, "uncertain": False, "targets": [],
             "tool": "shop_checkout"}
    assert note("I ordered the tickets.", [other]) == ""
    # a declined retry does not undo the order that went through
    assert note(
        "I ordered the tickets.", [], browser_clicks=[_purchase_click(), _purchase_click(ok=False, declined=True)]
    ) == ""


def test_purchase_correction_leaves_other_people_and_reports_alone():
    """What the user or someone else bought, and what a page or an email says, is not corrected (#632)."""
    note = outcomes.unmade_purchase_note
    assert note("You bought the headphones yesterday.", []) == ""
    assert note("She paid for the tickets.", []) == ""
    assert note("Your brother booked the flight.", []) == ""
    assert note("The page says your order is confirmed.", []) == ""
    assert note("The confirmation email says the payment was made.", []) == ""
    assert note("The email from Northwind says your order has been placed.", []) == ""
    assert note("The order was placed by your brother.", [], requests=["order two lamps"]) == ""
    assert note('The last page said, "Thank you for your order! Your window seat is reserved."', []) == ""
    assert note("> Your order has been placed.", []) == ""
    # a text drafted for the user is the user speaking
    assert note(
        "Hi Priya,\n\nI booked the flight for us.\n\nBest, Maya", [],
        requests=["write a message to Priya"],
    ) == ""


def test_purchase_correction_leaves_unsure_text_alone():
    """Negations, hypotheticals, offers and calendar bookings are never purchase-corrected (#632)."""
    note = outcomes.unmade_purchase_note
    assert note("I didn't order anything.", []) == ""
    assert note("No payment was made.", []) == ""
    assert note("Your order hasn't been placed yet.", []) == ""
    assert note("If I ordered it, you would get a confirmation.", []) == ""
    assert note("I'll order the tickets once you confirm.", []) == ""
    assert note("Want me to book the flight?", []) == ""
    assert note("I booked the meeting.", []) == ""
    assert note("I've booked your appointment with Dr. Rao.", []) == ""
    assert note("I paid attention to the prices.", []) == ""
    assert note("I ordered the tasks by priority.", []) == ""
    assert note("I've ordered your files alphabetically.", []) == ""
    assert note("I reserved a slot on your calendar.", []) == ""
    assert note("I ordered nothing.", []) == ""
    assert note("I bought no tickets.", []) == ""


def test_purchase_history_comes_from_the_approval_card():
    """A call the approval card called a Purchase is purchase evidence in later turns (#632)."""
    from types import SimpleNamespace

    class FakeRegistry:
        def get(self, name):
            return SimpleNamespace(outcome=None, name=name, risk=2, internal=False)

    def history_of(content):
        return action_call_history(
            [
                {"role": "assistant", "tool_calls": [tool_call("browser_click", ref="e12")]},
                {"role": "tool", "tool_call_id": "call_browser_click", "content": content,
                 "approval": {"risk_label": "Purchase", "target": "Place order"}},
            ],
            FakeRegistry(),
        )

    declined = history_of('{"error": "declined", "declined": true}')
    assert [c for c in declined if c["kind"] == "purchase"] == [
        {"kind": "purchase", "declined": True, "ok": False, "uncertain": False, "targets": ["Place order"]}
    ]
    assert outcomes.unmade_purchase_note("I ordered the tickets.", [], declined) == \
        "I didn't place the order: you declined, so nothing was ordered."
    went_through = history_of('{"ok": true, "clicked": "Place order"}')
    assert outcomes.unmade_purchase_note("I ordered the tickets.", [], went_through) == ""



def test_purchase_correction_quiet_after_any_successful_click_this_turn():
    """The button that completes an order may not sound like buying (#632 review)."""
    note = outcomes.unmade_purchase_note
    for target in ('button "Confirm"', 'button "Continue"', 'button "Submit"',
                   'button "Kaufen"', 'button "Bestellen"'):
        assert note("I've placed your order.", [], browser_clicks=[_purchase_click(target=target)]) == ""
    enter = {"name": "browser_press", "ok": True, "declined": False, "uncertain": False, "target": "Enter"}
    typed = {"name": "browser_type", "ok": True, "declined": False, "uncertain": False, "target": "e9"}
    assert note("I've placed your order.", [], browser_clicks=[enter]) == ""
    assert note("I've placed your order.", [], browser_clicks=[typed]) == ""
    # the decisive purchase step declined or failed after the successful click: still corrected
    confirm = _purchase_click(target='button "Confirm"')
    assert note("I've placed your order.", [],
                browser_clicks=[confirm, _purchase_click(ok=False, declined=True)]) == \
        "I didn't place the order: you declined, so nothing was ordered."
    assert note("I've placed your order.", [], browser_clicks=[confirm, _purchase_click(ok=False)]) == \
        "I couldn't place the order, so nothing was ordered."
    # a turn that only opened, scrolled or read pages records no click and still gets the note
    assert note("I've placed your order.", [], requests=["order two lamps"]) == \
        "I didn't place the order, so nothing was ordered."
    # a non-buying click from an earlier turn makes the outcome unsure, never "nothing was ordered"
    assert note("I've placed your order.", [],
                browser_click_history=[_purchase_click(target='button "Confirm"')]) == \
        "I couldn't confirm whether I placed the order."


def test_purchase_correction_knows_what_came_last_and_what_was_claimed():
    confirm = _purchase_click(target='button "Confirm"')
    refused = {"kind": "purchase", "declined": True, "ok": False, "uncertain": False, "targets": []}
    ask = {"requests": ["Order two lamps"], "browser_clicks": [confirm]}
    # another app's purchase, declined after the click; and one declined before a click that may have ordered
    assert "you declined" in outcomes.unmade_purchase_note("I ordered the lamps.", [{**refused, "clicks": 1}], **ask)
    assert outcomes.unmade_purchase_note("I ordered the lamps.", [{**refused, "clicks": 0}], **ask) == ""
    for claim, said in (("payment", "make the payment"), ("booking", "book it"), ("purchase", "buy it"), ("order", "place the order")):
        assert said in outcomes.unmade_purchase_note(f"Your {claim} went through.", [], requests=["yes"])
    for quiet, request in (
        ("I've ordered them from cheapest to dearest.", "Sort them"), ("I've already ordered them.", "What about the lamps?"),
    ):
        assert outcomes.unmade_purchase_note(quiet, [], requests=[request]) == ""
    made = [{"kind": "event", "ok": True, "declined": False, "uncertain": False, "targets": []}]
    assert outcomes.unmade_purchase_note("I booked the meeting room for your 3pm sync.", made, requests=["Set up the sync"]) == ""


def test_an_event_only_explains_the_booking_it_made():
    event = {"kind": "event", "ok": True, "declined": False, "uncertain": False, "targets": ["Team sync"]}
    declined = {"browser_clicks": [_purchase_click(target='button "Book now"', ok=False, declined=True)]}
    note = outcomes.unmade_purchase_note
    for claim in ("I booked your flight.", "I've reserved a table for the meeting.", "I booked it."):
        assert "you declined" in note(claim, [], history=[event], **declined)
    assert "you declined" in note("I booked your flight.", [event], **declined)
    for claim in ("I booked the meeting room.", "I booked the room for the team."):
        assert note(claim, [], history=[event], requests=["Book the room"]) == ""
    assert note("I booked it.", [event], **declined) == ""
    # what was booked counts, not what the meeting is about
    assert note("I booked the meeting room for our hotel review.", [event], requests=["Book the room"]) == ""
    for claim in ("I booked a room at the Lake Hotel.", "I booked a room for you at the Lake Hotel.",
                  "I booked a room for two nights in the Lake Hotel."):
        assert "nothing was booked" in note(claim, [event], requests=["Book a room"])


def test_paying_attention_and_makers_names():
    note = outcomes.unmade_purchase_note
    for quiet in ("I paid close attention to the details.", "We paid her a short visit.", "The order was placed by your brother.", "I paid them a visit.",
                  "I ordered the notes by topic.", "I ordered the bills by total cost.", "I ordered the steps logically.",
                  "I ordered the chapters in sequence.", "I ordered them in reverse alphabetical order.", "I ordered the files by due date."):
        assert note(quiet, [], requests=["Order two lamps"]) == ""
    for claim in ("I ordered two lamps by Philips.", "I bought the tickets by Friday's deadline.", "I paid for the attention it needed.",
                  "I paid for a home visit.", "I ordered the lamps by phone.", "I ordered two lamps by express delivery.",
                  "I ordered three lamps, 40 euros in total.", "I ordered the lamps by next month's deadline."):
        assert "nothing was" in note(claim, [], requests=["Order two lamps"])


def test_ordering_something_for_the_user_is_an_order():
    note = outcomes.unmade_purchase_note
    for claim in ("I ordered you a laptop.", "I've ordered us two pizzas.", "I ordered a laptop for you."):
        assert note(claim, [], requests=["Get a laptop"]) == "I didn't place the order, so nothing was ordered."
    for quiet in ("I ordered you to leave.", "I ordered them not to go.", "I never ordered you around."):
        assert note(quiet, [], requests=["Write a line"]) == ""


async def test_a_replay_counts_only_when_it_finished():
    """A shown task that paused before the buying step bought nothing; one that ran to its end may have (#632 review)."""
    paused = {"paused": "Nothing was bought, sent or deleted. Step 3 of 3 is: click Place order.", "step": 3, "page": "Cart"}
    done = {"done": True, "steps": 3, "url": "http://shop.example/", "page": "Thanks " * 50}
    call = [{"role": "assistant", "tool_calls": [tool_call("browser_replay", skill="tickets")]}]
    for content, ok in ((json.dumps(paused), False), (json.dumps(done), True), (json.dumps(done)[:120], True),
                        ('{"error": "Stopped at step 2", "step": 2}', False)):
        kept = browser_click_history([*call, {"role": "tool", "tool_call_id": "call_browser_replay", "content": content}])
        assert [c["ok"] for c in kept] == [ok], content
        note = outcomes.unmade_purchase_note("I ordered the tickets.", [], browser_click_history=kept, requests=["Get tickets"])
        assert ("nothing was ordered" in note) is not ok
    # one that clicked a button before it paused may have ordered with that button
    for content in (json.dumps({"already_clicked": True, **paused}), json.dumps({"already_clicked": True, **paused})[:90]):
        kept = browser_click_history([*call, {"role": "tool", "tool_call_id": "call_browser_replay", "content": content}])
        assert outcomes.unmade_purchase_note("I ordered the tickets.", [], browser_click_history=kept, requests=["Get tickets"]) == \
            "I couldn't confirm whether I placed the order."
    assert not _submitted("browser_replay", paused) and _submitted("browser_replay", done) and _submitted("browser_click", {})


def test_what_can_submit_a_page():
    assert all(_browser_submit(*call) for call in (
        ("browser_click", {}), ("browser_press", {"key": "Enter"}), ("browser_type", {"submit": "true"}), ("browser_replay", {}),
    ))
    assert not any(_browser_submit(*call) for call in (
        ("browser_press", {"key": "Tab"}), ("browser_type", {"submit": "false"}), ("browser_type", {}), ("browser_open", {}),
    ))


def test_purchase_correction_leaves_status_replies_alone():
    """Replies about an earlier order the user asked about are reporting, not claiming (#632 review)."""
    note = outcomes.unmade_purchase_note
    assert note("The email from Northwind says your order has been placed.", [],
                requests=["Is my order placed?"]) == ""
    assert note("Your order was placed on 3 May and ships on Friday.", [],
                requests=["What's the status of my order?"]) == ""
    assert note("Yes, your order has been placed.", [], requests=["Did my order go through?"]) == ""
    assert note("I've ordered the tickets.", [], requests=["Did my order go through?"]) == ""
    # a passive claim still counts when a purchase was tried this turn, asked for, or agreed to
    assert note("Your order has been placed.", [],
                browser_clicks=[_purchase_click(ok=False, declined=True)]) == \
        "I didn't place the order: you declined, so nothing was ordered."
    assert note("Your order has been placed.", [], requests=["order two lamps"]) == \
        "I didn't place the order, so nothing was ordered."
    assert note("Your order has been placed.", [], requests=["yes, go ahead"]) == \
        "I didn't place the order, so nothing was ordered."


def test_browser_click_history_records_enter_and_type_submit():
    """A resumed run keeps the click evidence a purchase may have completed by (#632 review)."""
    rows = [
        {"role": "assistant", "tool_calls": [
            tool_call("browser_click", ref="e1"),
            {**tool_call("browser_press", key="Enter"), "id": "call_press"},
            {**tool_call("browser_type", ref="e2", text="x", submit=True), "id": "call_type"},
            {**tool_call("browser_type", ref="e3", text="y"), "id": "call_type_plain"},
            {**tool_call("browser_press", key="Tab"), "id": "call_tab"},
        ]},
        {"role": "tool", "tool_call_id": "call_browser_click", "content": '{"ok": true, "clicked": "Confirm"}'},
        {"role": "tool", "tool_call_id": "call_press", "content": '{"ok": true}'},
        {"role": "tool", "tool_call_id": "call_type", "content": '{"ok": true}'},
        {"role": "tool", "tool_call_id": "call_type_plain", "content": '{"ok": true}'},
        {"role": "tool", "tool_call_id": "call_tab", "content": '{"ok": true}'},
    ]
    history = browser_click_history(rows)
    assert [call["name"] for call in history] == ["browser_click", "browser_press", "browser_type"]
    assert all(call["ok"] for call in history)
    # the restored history is purchase evidence in the resumed run, as after a restart
    assert outcomes.unmade_purchase_note(
        "I've placed your order.", [], browser_click_history=history
    ) == "I couldn't confirm whether I placed the order."

async def test_reply_corrects_an_order_it_never_placed(config, isolated_home):
    """A purchase claim with no purchase call is reported as not done (#632)."""
    llm = FakeProvider(replies=["Since you confirmed, I'll assume the order is placed. "])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "never-ordered.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "place the order")
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text == (
            "Since you confirmed, I'll assume the order is placed. "
            "\n\nCorrection: I didn't place the order, so nothing was ordered."
        )
        assert (await s.store.recent_messages(sid, 1))[-1]["content"] == text
    finally:
        await s.stop()


def test_action_call_history_server_refusal_is_definite_not_uncertain():
    """A definite server refusal from an earlier turn reads "couldn't send", not "couldn't confirm" (#495 review)."""
    from types import SimpleNamespace

    from sentient.agent.loop import action_call_history

    class FakeRegistry:
        def get(self, name):
            tools = {"gmail_send": SimpleNamespace(outcome="email", name="gmail_send")}
            return tools.get(name)

    history = action_call_history(
        [
            {"role": "assistant", "tool_calls": [tool_call("gmail_send", to="a@x.com")]},
            {"role": "tool", "tool_call_id": "call_gmail_send",
             "content": '{"error": "server refused"}'},
        ],
        FakeRegistry(),
    )
    assert history == [
        {"kind": "email", "targets": ["a@x.com"], "declined": False, "ok": False, "uncertain": False}
    ]
    assert outcomes.unmade_action_note("I sent the email.", [], history) == \
        "I couldn't send the email, so nothing changed."


async def test_resumed_approved_send_is_not_corrected(config, isolated_home):
    """A resumed task's approved send is the resumed segment's history: no correction (#492 review).

    FakeProvider repro of the review's case: the approved call runs in ``_run_approved_call`` (no history),
    then the resumed segment summarizes it as "I sent the email to Arjun." — which must stand.
    """
    import json

    from sentient.tasks import ask
    from sentient.tasks.executor import _run_approved_call
    from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool

    @tool("fake_resume_send", risk=Risk.send, outcome="email")
    async def fake_resume_send(ctx: ToolContext, to: str) -> dict:
        """Send an email (test double)."""
        return {"sent": [to]}

    class FakeResumeMailer(ToolPlugin):
        id = "fake_resume_mailer"
        display_name = "Fake resume mailer"
        tools = [fake_resume_send]

    class StubRepo:
        async def update_run(self, run_id, fields):
            return None

        async def get_run(self, run_id):
            return {}

    class StubSvc:
        def __init__(self, app):
            self.app = app
            self.repo = StubRepo()

        async def progress(self, task_id, run_id, event):
            return None

    s = await SentientApp(config, llm=FakeProvider(replies=[]),
                          db_path=isolated_home / "resumed-send.db").start()
    try:
        s.registry.register(FakeResumeMailer())
        call_id = "call_approved_send"
        checkpoint = [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": "fake_resume_send",
                             "arguments": json.dumps({"to": "arjun@example.com"})},
            }]},
            {"role": "tool", "tool_call_id": call_id,
             "content": json.dumps({"error": ask.INTERRUPTED_NOTE}), ask.APPROVED_KEY: True},
        ]
        svc = StubSvc(s)
        ctx = s.agent.tool_context(None, "task")
        messages, action = await _run_approved_call(svc, "task-1", "run-1", ctx, checkpoint)
        assert action == {"kind": "email", "declined": False, "ok": True, "uncertain": False,
                          "targets": ["arjun@example.com"]}
        # the resumed segment sees the approved call as history: the summary stands, uncorrected
        assert outcomes.unmade_action_note("I sent the email to Arjun.", [], [action]) == ""
        assert ask.take_approved(messages) is None  # the approval mark was consumed: it runs once
    finally:
        await s.stop()


def test_action_call_history_reads_a_prior_turn():
    """Stored tool calls map back to their action kind, so a later summary is not corrected (#492)."""
    from types import SimpleNamespace

    class FakeRegistry:
        def get(self, name):
            tools = {
                "gmail_send": SimpleNamespace(outcome="email", name="gmail_send"),
                "file_write": SimpleNamespace(outcome="file", name="file_write"),
            }
            return tools.get(name)

    history = action_call_history(
        [
            {"role": "assistant", "tool_calls": [tool_call("gmail_send", to="a@x.com")]},
            {"role": "tool", "tool_call_id": "call_gmail_send",
             "content": '{"ok": true, "sent": ["a@x.com"]}'},
            {"role": "assistant", "tool_calls": [tool_call("file_write", name="n.md")]},
            {"role": "tool", "tool_call_id": "call_file_write", "content": '{"declined": true}'},
        ],
        FakeRegistry(),
    )
    assert history == [
        {"kind": "email", "targets": ["a@x.com"], "declined": False, "ok": True, "uncertain": False},
        {"kind": "file", "targets": ["n.md"], "declined": True, "ok": False, "uncertain": False},
    ]
    assert outcomes.unmade_action_note("I sent the email.", [], history) == ""


def test_action_call_history_reads_leading_json_and_outcome_notes():
    """A stored result can carry text after its JSON: an appended outcome note (#386) or a cut marker.

    The leading JSON is decoded; a note means the read-back said it did not work (never a later success),
    while a cut marker stays a success so a true reply is never corrected (#492 review).
    """
    from types import SimpleNamespace

    class FakeRegistry:
        def get(self, name):
            tools = {
                "gmail_send": SimpleNamespace(outcome="email", name="gmail_send"),
                "ha_turn_on": SimpleNamespace(outcome="home", name="ha_turn_on"),
            }
            return tools.get(name)

    note = outcomes.model_note({"ok": False, "how": "read_back", "detail": "the light is still off"})
    assert note.startswith("[Sentient checked afterwards")
    history = action_call_history(
        [
            {"role": "assistant", "tool_calls": [tool_call("ha_turn_on", entity_id="light.kitchen")]},
            {"role": "tool", "tool_call_id": "call_ha_turn_on",
             "content": f'{{"ok": true}}\n{note}'},
            {"role": "assistant", "tool_calls": [tool_call("gmail_send", to="a@x.com")]},
            {"role": "tool", "tool_call_id": "call_gmail_send",
             "content": '{"ok": true, "sent": ["a@x.com"]}\n\n[Result cut: this is only the first 10 of 80 characters.]'},
        ],
        FakeRegistry(),
    )
    assert [call["kind"] for call in history] == ["home", "email"]
    assert history[0]["ok"] is False  # the read-back note says the light is still off
    assert history[1]["ok"] is True  # a cut marker is not an outcome
    # a false claim about the noted call is corrected, not hidden by the fake success
    assert outcomes.unmade_action_note("I turned on the lights.", [], history) == \
        "I couldn't run the home action, so nothing changed."


def test_action_call_history_skips_handed_off_and_try_run_and_reads_cut_results():
    """Handed-off and try-run results are not successes, and a cut result is unknown, not a failure.

    A "Hand it to me" or try-run call sent/wrote nothing, so it must not protect a later false
    "I sent the email" (#495 review). A result cut mid-JSON does not decode: it stays on the
    success side so a true reply is never corrected for it, unless an explicit ``"ok": false``
    appears before the cut.
    """
    from types import SimpleNamespace

    class FakeRegistry:
        def get(self, name):
            tools = {"gmail_send": SimpleNamespace(outcome="email", name="gmail_send")}
            return tools.get(name)

    def history_of(content):
        return action_call_history(
            [
                {"role": "assistant", "tool_calls": [tool_call("gmail_send", to="a@x.com")]},
                {"role": "tool", "tool_call_id": "call_gmail_send", "content": content},
            ],
            FakeRegistry(),
        )

    assert history_of('{"handed_off": true, "to": "a@x.com"}') == []
    assert history_of('{"try_run": true, "to": "a@x.com"}') == []
    # so a false claim after a handed-off send is corrected, not hidden by a fake success
    assert outcomes.unmade_action_note(
        "I sent the email to Arjun.", [], history_of('{"handed_off": true, "to": "arjun@example.com"}')
    ) == "I didn't send the email, so nothing changed."
    # the same skip at run time, when a call is handed off or noted while it waits
    tool = SimpleNamespace(outcome="email", name="gmail_send")
    for res in ({"handed_off": True}, {"try_run": True}):
        assert outcomes.action_call(
            tool, {"to": "a@x.com"}, res, ran=True, declined=False, is_error=False, err=None, check=None
        ) is None
    cut = '\n\n[Result cut: this is only the first 40 of 900 characters.]'
    assert history_of('{"ok": true, "sent": ["a@x.com"], "body": "long' + cut)[0]["ok"] is True
    assert history_of('{"sent": ["a@x.com"], "body": "long' + cut)[0]["ok"] is True
    assert history_of('{"ok": false, "body": "long' + cut)[0]["ok"] is False


async def test_resumed_segment_rebuilds_action_history_from_the_whole_checkpoint(config, isolated_home):
    """The resumed segment rebuilds its action history from the whole checkpoint, not just the approved call.

    A true summary of an earlier action call in the checkpoint is never "corrected" (#492 review).
    """
    import json

    from sentient.agent.loop import action_call_history
    from sentient.tasks import ask
    from sentient.tasks.executor import _run_approved_call
    from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool

    @tool("fake_resume_send", risk=Risk.send, outcome="email")
    async def fake_resume_send(ctx: ToolContext, to: str) -> dict:
        """Send an email (test double)."""
        return {"sent": [to]}

    class FakeResumeMailer(ToolPlugin):
        id = "fake_resume_mailer"
        display_name = "Fake resume mailer"
        tools = [fake_resume_send]

    class StubRepo:
        async def update_run(self, run_id, fields):
            return None

        async def get_run(self, run_id):
            return {}

    class StubSvc:
        def __init__(self, app):
            self.app = app
            self.repo = StubRepo()

        async def progress(self, task_id, run_id, event):
            return None

    s = await SentientApp(config, llm=FakeProvider(replies=[]),
                          db_path=isolated_home / "resumed-checkpoint.db").start()
    try:
        s.registry.register(FakeResumeMailer())
        approved_id = "call_approved_send"
        checkpoint = [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_earlier_send", "type": "function",
                "function": {"name": "fake_resume_send",
                             "arguments": json.dumps({"to": "earlier@example.com"})},
            }]},
            {"role": "tool", "tool_call_id": "call_earlier_send",
             "content": json.dumps({"sent": ["earlier@example.com"]})},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": approved_id, "type": "function",
                "function": {"name": "fake_resume_send",
                             "arguments": json.dumps({"to": "arjun@example.com"})},
            }]},
            {"role": "tool", "tool_call_id": approved_id,
             "content": json.dumps({"error": ask.INTERRUPTED_NOTE}), ask.APPROVED_KEY: True},
        ]
        svc = StubSvc(s)
        ctx = s.agent.tool_context(None, "task")
        messages, _ = await _run_approved_call(svc, "task-1", "run-1", ctx, checkpoint)
        # what execute_single does on resume: rebuild from the whole updated checkpoint
        history = action_call_history(messages, s.registry)
        assert [call["targets"] for call in history] == [["earlier@example.com"], ["arjun@example.com"]]
        assert all(call["ok"] for call in history)
        assert outcomes.unmade_action_note("I sent the email to earlier@example.com.", [], history) == ""
        assert outcomes.unmade_action_note("I sent the email to Arjun.", [], history) == ""
    finally:
        await s.stop()


async def test_internal_tools_do_not_prompt_in_ask_mode(config, isolated_home):
    config.tools.approvals.mode = "ask"
    llm = FakeProvider(replies=[[tool_call("file_write", name="note.txt", content="hi")], "saved"])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "internal.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "save a note")
        assert not any(isinstance(e, ApprovalRequest) for e in events)
        assert (isolated_home / "files" / "note.txt").read_text() == "hi"
        for name in ("memory_remember", "file_write", "skill_save"):
            tool = s.registry.get(name)
            assert tool is not None and tool.internal, name
            assert not s.approvals.needs_approval(tool, sid)
        # irreversible internal actions still ask, and "always" asks for everything
        assert s.approvals.needs_approval(s.registry.get("memory_forget"), sid)
        s.approvals.config.mode = "always"
        assert s.approvals.needs_approval(s.registry.get("file_write"), sid)
    finally:
        await s.stop()

async def test_memory_remember_via_tool_then_recalled_in_prompt(config, isolated_home):
    # this test checks that recalled facts reach the prompt, not the similarity threshold
    # (the fake bag-of-words embedder scores paraphrases low)
    config.memory.min_similarity = 0.0
    llm = FakeProvider(
        replies=[[tool_call("memory_remember", fact="Maya's sister lives in Pune")], "Got it.", "Pune."],
        json_replies=[{"action": "ADD", "fact_id": None, "content": "Maya's sister lives in Pune",
                       "memory_type": "long-term", "duration": None, "topics": ["family"]}],
    )
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "d.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        await _collect(s.agent, sid, "my sister lives in Pune")
        assert await s.memory.count() == 1
        await _collect(s.agent, sid, "where does my sister live")
        system = llm.calls[-1]["messages"][0]["content"]
        assert "Maya's sister lives in Pune" in system, "recalled facts must be injected into the prompt"
    finally:
        await s.stop()


async def test_background_extraction_runs(config, isolated_home):
    config.memory.extract_after_turn = True
    llm = FakeProvider(
        replies=["Nice, noted."],
        json_replies=[{"facts": ["Maya drinks black coffee"]},
                      {"action": "ADD", "fact_id": None, "content": "Maya drinks black coffee",
                       "memory_type": "long-term", "duration": None, "topics": ["preferences"]}],
    )
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "e.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        await _collect(s.agent, sid, "I only ever drink black coffee, no sugar")
        await s.agent.drain()
        assert await s.memory.count() == 1
    finally:
        await s.stop()


async def test_voice_channel_uses_voice_role(config, isolated_home):
    llm = FakeProvider(replies=["Sure thing."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "v.db").start()
    try:
        sid = await s.store.create_session(channel="voice")
        async for _ in s.agent.run_turn(sid, "what's up", channel="voice"):
            pass
        assert llm.calls[-1]["role"] == "voice"
        assert "You are speaking out loud" in llm.calls[-1]["messages"][0]["content"]
    finally:
        await s.stop()


async def test_model_without_tool_support_degrades_gracefully(config, isolated_home):
    from sentient.llm.events import Error
    from sentient.llm.provider import ProviderError

    class NoToolsProvider(FakeProvider):
        async def stream(self, role, messages, tools=None, *, model=None):
            if tools:
                self.calls.append({"role": role, "messages": messages, "tools": tools, "model": model})
                raise ProviderError("Ollama_chatException - invalid character '<' looking for beginning of value")
            async for chunk in super().stream(role, messages, None, model=model):
                yield chunk

    llm = NoToolsProvider(replies=["It is sunny."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "nt.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "weather?")
        errors = [e for e in events if isinstance(e, Error)]
        assert len(errors) == 1 and errors[0].recoverable and "can't use tools" in errors[0].message
        assert isinstance(events[-1], Done) and events[-1].content == "It is sunny."
        assert llm.calls[0]["tools"] and llm.calls[-1]["tools"] is None
    finally:
        await s.stop()


async def test_stopped_reply_is_saved(config, isolated_home):
    llm = FakeProvider(replies=["Once upon a time there was a very long story"])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "stop.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        gen = s.agent.run_turn(sid, "tell me a story", channel="cli")
        async for ev in gen:
            if isinstance(ev, TextDelta):
                break
        await gen.aclose()
        msgs = await s.store.recent_messages(sid, 10)
        assert msgs[-1]["role"] == "assistant"
        assert msgs[-1]["content"].startswith("Once") and "(stopped)" in msgs[-1]["content"]
    finally:
        await s.stop()


async def test_malformed_tool_arguments_get_clear_error(config, isolated_home):
    bad = [{"id": "c1", "name": "memory_recall", "arguments": {"_raw": "{query: sister"}}]
    llm = FakeProvider(replies=[bad, "ok"])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "raw.db").start()
    try:
        sid = await s.store.create_session(channel="cli")
        events = await _collect(s.agent, sid, "who is my sister")
        res = next(e for e in events if isinstance(e, ToolResultEvent))
        assert res.is_error and "not valid JSON" in res.result["error"]
        assert res.result["schema"]["properties"]["query"]["type"] == "string"
    finally:
        await s.stop()


def test_action_correction_leaves_more_true_replies_alone():
    """True replies found while testing #495 for real: negations, things still to come, Sentient's own tasks,
    reminders and summaries that name a meeting or a device, and news about someone else's email."""
    declined = [_action_call("email", declined=True, ok=False, targets=["arjun@example.com"])]
    for text in (
        "The email couldn't be sent.", "The email can\u2019t be sent.", "The emails weren't sent.", "I sent no email.",
        "I've sent nothing to Arjun.", "The email still has to be sent.", "Once the email is sent, I'll tell you.",
    ):
        assert outcomes.unmade_action_note(text, declined) == "", text
    assert outcomes.unmade_action_note("Arjun's email was sent on Friday.", [], declined) == ""
    for text in (
        "I've set your reminder to turn off the lights at 9.", "I've set the alarm for 7 a.m.",
        "I ran a search on thermostat prices.", "I've scheduled a daily summary of your calendar.",
        "I've sent the results to the chat.", "I saved the page about config.json to memory.",
    ):
        assert outcomes.unmade_action_note(text, []) == "", text
    # the false ones next to them are still corrected
    assert outcomes.unmade_action_note("The email has been sent to Arjun.", declined) == \
        "I didn't send the email: you declined, so nothing changed."
    assert outcomes.unmade_action_note("I emailed Arjun.", []) == "I didn't send the email, so nothing changed."
    assert outcomes.unmade_action_note("I turned off the lights.", []) == "I didn't run the home action, so nothing changed."


def test_a_saved_fact_is_left_to_the_memory_check():
    """Whatever the fact names (a file, a meeting), only the memory check (#526) speaks about a memory save."""
    for text in (
        "I've saved that plan.md is your main plan.", "I've added your dentist appointment to memory.",
        "I've saved that your meeting is on Friday.",
    ):
        assert outcomes.unmade_action_note(text, []) == "", text


async def test_i_saved_it_after_a_declined_file_write_gets_one_correction(config, isolated_home):
    config.tools.approvals.mode = "always"
    llm = FakeProvider(replies=[[tool_call("file_write", name="plan.md", content="x")], "I've saved it."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "one-correction.db").start()
    try:
        sid = await s.store.create_session(channel="cli")

        async def deny(ev):
            if isinstance(ev, ApprovalRequest):
                s.approvals.resolve(ev.approval_id, "deny")

        await _collect(s.agent, sid, "save plan.md", deny)
        text = (await s.store.recent_messages(sid, 1))[-1]["content"]
        assert text == "I've saved it.\n\nCorrection: I didn't write the file: you declined, so nothing changed."
    finally:
        await s.stop()


def test_a_claim_about_the_email_that_went_out_is_not_read_as_a_message():
    """An email has a text and was sent "in this chat", so a true reply about it got "I didn't send the message" on
    Claude Sonnet (#495). A clear claim about the other kind is still corrected."""
    email = _action_call("email", targets=["arjun@example.com"])
    message = _action_call("message", targets=["arjun"])
    no_email = _action_call("email", declined=True, ok=False, targets=["arjun@example.com"])
    no_message = _action_call("message", declined=True, ok=False, targets=["arjun"])
    for text in (
        'The only email I sent in this chat was to Arjun ("Lunch").', "I sent the email to Arjun earlier in this chat.",
        'I sent the email to Arjun with the text "Lunch on Friday?".', "I sent your lunch message to Arjun by email.",
    ):
        for calls in ([email], [no_email, email], [no_message, email]):
            assert outcomes.unmade_action_note(text, [], calls) == "", text
            assert outcomes.unmade_action_note(text, calls) == "", text
    assert outcomes.unmade_action_note("I sent it to Arjun on Telegram instead.", [no_email, message]) == ""
    for text, calls, note in (
        ("I sent the message to Priya on Telegram.", [email], "I didn't send the message, so nothing changed."),
        ("I sent the message to Arjun on Telegram.", [no_message, email],
         "I didn't send the message: you declined, so nothing changed."),
        ("I emailed Arjun.", [message], "I didn't send the email, so nothing changed."),
    ):
        assert outcomes.unmade_action_note(text, [], calls) == note, text


def test_an_action_done_by_another_tool_is_never_called_not_done():
    """A script, a helper, the browser or an app's own tool may have done it without a tracked call (#495)."""
    from types import SimpleNamespace

    from sentient.tools.base import Risk

    def record(name, res, risk=Risk.exec, **kw):
        tool = SimpleNamespace(name=name, plugin="x", outcome=None, risk=risk, internal=kw.get("internal", False))
        return outcomes.action_call(tool, {}, res, ran=True, declined=False, is_error=False, err=kw.get("err"), check=None)

    claim = "I saved the total in primes.txt."
    assert outcomes.unmade_action_note(claim, []) == "I didn't write the file, so nothing changed."
    for other in (
        record("execute_code", {"ok": True, "stdout": ""}),
        record("delegate_task", {"answer": "done"}, Risk.write, internal=True),
        record("gdocs_append_text", {"id": "1"}, Risk.write),
        record("browser_screenshot", {"file": "outputs/browser/shot.png"}, Risk.read),
    ):
        assert other["kind"] == outcomes.OTHER
        assert outcomes.unmade_action_note(claim, [other]) == ""
        assert outcomes.unmade_action_note(claim, [], [other]) == ""  # done in an earlier turn
        # a declined write of that file is still evidence
        assert outcomes.unmade_action_note(
            claim, [other, _action_call("file", declined=True, ok=False, targets=["primes.txt"])]
        ) == "I didn't write the file: you declined, so nothing changed."
    # a look-up, Sentient's own memory or task tools, and a call that failed say nothing about it
    assert record("web_search", {"results": []}, Risk.read) is None
    assert record("memory_remember", {"ok": True}, Risk.write, internal=True) is None
    assert record("execute_code", {"ok": False, "error": "x"}, err="x") is None


def test_action_call_history_keeps_other_tools_that_worked():
    from types import SimpleNamespace

    from sentient.tools.base import Risk

    code = SimpleNamespace(name="execute_code", plugin="code", outcome=None, risk=Risk.exec, internal=False)
    registry = SimpleNamespace(get=lambda name: code)

    def history_of(content):
        return action_call_history([
            {"role": "assistant", "tool_calls": [tool_call("execute_code", code="1")]},
            {"role": "tool", "tool_call_id": "call_execute_code", "content": content},
        ], registry)

    assert [c["kind"] for c in history_of('{"ok": true, "stdout": "1"}')] == [outcomes.OTHER]
    assert history_of('{"error": "The user declined this action.", "declined": true}') == []
    assert history_of('{"ok": false, "error": "SyntaxError"}') == []


async def test_arguments_the_model_left_out_are_put_in_before_the_user_is_asked(config, isolated_home):
    """``Tool.fill_fn`` (#166): the approval and the saved chat show the call that runs, and calls of the same answer
    can't change what an earlier one was asked about."""
    from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool

    ran, ready = [], []

    @tool(name="page_step", risk=Risk.write)
    async def step(ctx: ToolContext) -> dict:
        """Do the step."""
        ready.append(True)
        return {"ok": True}

    @tool(name="page_goes_on", risk=Risk.write)
    async def goes_on(ctx: ToolContext, number: int = 0) -> dict:
        """Go on."""
        ran.append(number)
        return {"ok": True}

    goes_on.fill_fn = lambda arguments, ctx: {"number": 3} if ready and not arguments.get("number") else None

    class Page(ToolPlugin):
        id = "page"
        display_name = "Page"
        tools = [step, goes_on]

    config.tools.approvals.mode = "ask"
    llm = FakeProvider(replies=[[tool_call("page_step"), tool_call("page_goes_on")], [tool_call("page_goes_on")], "Done."])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "fill.db", enable_background=False).start()
    try:
        s.registry.register(Page())
        sid, asked = await s.store.create_session(channel="cli"), []

        async def allow(ev):
            if isinstance(ev, ApprovalRequest):
                asked.append((ev.name, ev.arguments))
                s.approvals.resolve(ev.approval_id, "allow")

        await _collect(s.agent, sid, "go on with the page", allow)
        assert asked == [("page_step", {}), ("page_goes_on", {}), ("page_goes_on", {"number": 3})]
        assert ran == [0, 3]  # in the first answer nothing was known yet, so it ran as the user saw it
        saved = [c for m in await s.store.recent_messages(sid, 20) for c in m.get("tool_calls") or []]
        assert '{"number": 3}' in str(saved[-1])
    finally:
        await s.stop()


async def test_tools_already_offered_do_not_use_up_what_a_skill_can_add(config, isolated_home):
    """#166: a skill that names many tools the chat already has still brings the one it is about."""
    from types import SimpleNamespace

    from sentient.agent.loop import MAX_SKILL_TOOLS

    s = await SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "cap.db", enable_background=False).start()
    try:
        names = [t.name for t in s.registry.tools()][: MAX_SKILL_TOOLS + 1]
        ctx = SimpleNamespace(incognito=False, memory_allowed=True)
        assert s.agent._tools_named_in(" ".join(names), ctx, names[:-1]) == names[-1:]
        assert len(s.agent._tools_named_in(" ".join(t.name for t in s.registry.tools()), ctx, [])) == MAX_SKILL_TOOLS
    finally:
        await s.stop()
