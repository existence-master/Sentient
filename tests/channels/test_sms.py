"""SMS through the user's own Twilio number (#107): texts are fetched, never pushed, and a text never approves."""

from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest
import respx

from sentient.channels import ChannelError
from sentient.channels.sms import SMS_LIMIT
from tests.channels.conftest import _no_sleep, until
from tests.channels.test_approvals_outside_app import WRITE_A
from tests.channels.test_approvals_outside_app import _waiting_task as _task_needing_approval
from tests.channels.test_group_chats import _mail
from tests.channels.test_task_questions import ASK_FLIGHT, FLIGHTS, RESULT, _executor_answer
from tests.channels.test_task_questions import _waiting_task as _task_with_question
from tests.conftest import tool_call

SID, AUTH = "AC" + "1" * 32, "a" * 32
NUMBER, PHONE, STRANGER = "+15550100123", "+15550100200", "+15550100999"
FIELDS = {"account_sid": SID, "auth_token": AUTH, "phone_number": "+1 (555) 010-0123"}
_ids = itertools.count(1)


def failed(status: int, code: int, message: str) -> httpx.Response:
    return httpx.Response(status, json={"code": code, "message": message, "status": status})


class FakeTwilio:
    """The three Twilio calls Sentient makes. ``queue`` holds answers given before the normal ones."""

    def __init__(self) -> None:
        self.inbox: list[dict] = []
        self.sent: list[dict[str, str]] = []
        self.polls: list[httpx.Request] = []
        self.queue: list[Any] = []
        self.numbers = [{"phone_number": NUMBER, "capabilities": {"sms": True}}]

    def mount(self, router: respx.MockRouter) -> None:
        router.route(host="api.twilio.com").mock(side_effect=self.handle)

    def text(self, body: str, sender: str = PHONE, **extra: Any) -> dict:
        message = {"sid": f"SM{next(_ids):032d}", "from": sender, "to": NUMBER, "body": body, "direction": "inbound",
                   "status": "received", "num_media": "0", **extra}
        self.inbox.insert(0, message)  # newest first, like Twilio
        return message

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] != httpx.BasicAuth(SID, AUTH)._auth_header:
            return failed(401, 20003, "Authenticate")
        resource = request.url.path.removeprefix(f"/2010-04-01/Accounts/{SID}/")
        if resource == "IncomingPhoneNumbers.json":
            return httpx.Response(200, json={"incoming_phone_numbers": self.numbers})
        assert resource == "Messages.json"
        if request.method == "GET":
            self.polls.append(request)
        if self.queue:
            item = self.queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if request.method == "GET":
            return httpx.Response(200, json={"messages": self.inbox})
        self.sent.append({k: v[0] for k, v in parse_qs(request.content.decode()).items()})
        return httpx.Response(201, json={"sid": f"SM{next(_ids):032d}", "status": "queued"})

    def texts(self, to: str = PHONE) -> list[str]:
        return [m["Body"] for m in self.sent if m["To"] == to]


class Phone:
    def __init__(self, app, api: FakeTwilio):
        self.app, self.api, self.ch = app, api, app.channels.channels["sms"]

    async def say(self, body: str, sender: str = PHONE, **extra: Any) -> None:
        self.ch.dispatch(self.api.text(body, sender, **extra))
        await self.ch.wait_idle()

    async def pair(self) -> dict:
        code = (await self.app.channels.create_pairing("sms"))["code"]
        await self.say(f"/pair {code}")
        chat = await self.app.channels.store.chat("sms", PHONE)
        assert chat is not None
        return chat


@pytest.fixture
async def phone(app):
    fake = FakeTwilio()
    with respx.mock(assert_all_called=False) as router:
        fake.mount(router)
        await app.channels.connect("sms", FIELDS)
        p = Phone(app, fake)
        p.ch.sleep = _no_sleep
        await p.ch.open()
        try:
            yield p
        finally:
            await p.ch.stop_runtime()


# ---------------------------------------------------------------------------- connect


async def test_connect_checks_the_account_and_keeps_the_keys_in_the_keychain(app, keychain):
    fake = FakeTwilio()
    with respx.mock(assert_all_called=False) as router:
        fake.mount(router)
        for change, problem in (
            ({"account_sid": "nope"}, "Account SID"),
            ({"auth_token": "nope"}, "Auth Token"),
            ({"phone_number": "555 0100"}, "country code"),
            ({"auth_token": "b" * 32}, "didn't accept"),
            ({"phone_number": "+15550100124"}, "isn't a number in that Twilio account"),
        ):
            with pytest.raises(ChannelError, match=problem):
                await app.channels.connect("sms", {**FIELDS, **change})
        fake.numbers[0]["capabilities"] = {"sms": False, "voice": True}
        with pytest.raises(ChannelError, match="can't send or receive texts"):
            await app.channels.connect("sms", FIELDS)
        assert keychain == {}
        fake.numbers[0]["capabilities"] = {"sms": True}
        channel = await app.channels.connect("sms", FIELDS)
    assert channel["status"] == "connected" and channel["account_label"] == NUMBER
    assert json.loads(keychain["channel_sms_twilio"]) == {"sid": SID, "auth_token": AUTH, "number": NUMBER}
    rows = [dict(r) for r in await app.store.fetchall("SELECT * FROM channel_state")]
    assert AUTH not in json.dumps(rows) + app.config.model_dump_json()
    assert app.channels.channels["sms"].redact(f"bad {AUTH}") == "bad <token>"


# ---------------------------------------------------------------------------- texting


async def test_only_paired_phones_are_answered(phone, llm):
    await phone.say("hello", STRANGER)
    await phone.say("/help", STRANGER)
    await phone.say("/pair 123456", STRANGER)  # no code is waiting, so nobody is guessing one
    assert phone.api.sent == [] and llm.calls == []
    await phone.pair()
    assert "Paired!" in phone.api.texts()[-1]
    llm.replies = ["It is noon."]
    await phone.say("what time is it")
    assert phone.api.sent[-1] == {"To": PHONE, "From": NUMBER, "Body": "It is noon.", "SmartEncoded": "true"}


async def test_a_text_can_stop_everything_but_not_start_it_again(phone):
    await phone.pair()
    await phone.say("/stopall")
    assert phone.app.stopped and "Press Resume in the Sentient app" in phone.api.texts()[-1]
    await phone.say("/resume")
    assert phone.app.stopped and "press Resume in the Sentient app" in phone.api.texts()[-1]
    assert "/resume" not in "".join(phone.api.texts())


async def test_a_text_the_list_leaves_out_once_isnt_read_twice(phone):
    got: list[str] = []
    phone.ch.dispatch = lambda m: got.append(m["body"])
    rounds = 0

    async def between(_seconds: float) -> None:
        nonlocal rounds, left_out
        rounds += 1
        if rounds == 1:
            left_out = phone.api.text("open the garage")
        elif rounds == 2:
            phone.api.inbox.remove(left_out)
            phone.api.text("thanks")
        elif rounds == 3:
            phone.api.inbox.append(left_out)
        elif rounds == 5:
            phone.api.queue = [failed(401, 20003, "Authenticate")]

    left_out: dict = {}
    phone.ch.sleep = between
    await asyncio.wait_for(phone.ch.run(), 30)
    assert got == ["open the garage", "thanks"]


async def test_replies_are_plain_text_in_pieces_twilio_accepts(phone, llm):
    await phone.pair()
    llm.replies = ["**Done.** See [the page](https://example.com/a)."]
    await phone.say("go")
    assert phone.api.texts()[-1] == "Done. See the page (https://example.com/a)."
    before = len(phone.api.sent)
    llm.replies = ["- word & word\n" * 400]
    phone.app.config.channels.sms.stream_edits = True  # a text can't be edited, so this changes nothing
    await phone.say("more")
    pieces = phone.api.texts()[before:]
    assert len(pieces) > 1 and all(len(p) <= SMS_LIMIT for p in pieces)
    assert "".join(pieces).count("word & word") == 400


async def test_attachments_and_stop(phone, llm):
    await phone.pair()
    before = len(phone.api.sent)
    await phone.say("STOP")
    assert len(phone.api.sent) == before and llm.calls == []
    await phone.say("", num_media="1")
    assert "only read text" in phone.api.texts()[-1] and llm.calls == []
    phone.api.queue = [failed(400, 21610, "Attempt to send to unsubscribed recipient")]
    assert "texted STOP" in (await phone.app.channels.test("sms", PHONE))["error"]


# ---------------------------------------------------------------------------- a text never approves


async def test_a_reply_cant_approve_and_the_app_can(phone, llm):
    phone.app.config.tools.approvals.mode = "always"
    await phone.pair()
    llm.replies = [[tool_call("file_write", name="note.txt", content="milk")], "It is noon."]
    phone.ch.dispatch(phone.api.text("what time is it"))
    await until(lambda: bool(phone.app.approvals.pending_ids()))
    await until(lambda: "I need your OK" in phone.api.texts()[-1])
    assert "file write" in phone.api.texts()[-1] and "in the Sentient app" in phone.api.texts()[-1]
    [approval] = phone.app.approvals.pending_ids()
    for answer in ("1", "yes", "allow"):
        await phone.ch._receive(phone.api.text(answer))
    await phone.ch.handle_button(PHONE, "SM1", f"ap:a:{approval}")
    assert list(phone.app.approvals.pending_ids()) == [approval]
    assert phone.app.approvals.resolve(approval, "allow", via="desktop")
    await phone.ch.wait_idle()
    assert "It is noon." in phone.api.texts()


async def test_always_allow_doesnt_cover_a_send_asked_for_by_text(phone, llm):
    log: list[str] = []
    phone.app.registry.register(_mail(log))
    phone.app.config.tools.approvals.rules = {"mail": "allow"}
    await phone.pair()
    llm.replies = [[tool_call("mail_send", to="ravi@example.com", body="hi")], "Okay."]
    phone.ch.dispatch(phone.api.text("email ravi"))
    await until(lambda: bool(phone.app.approvals.pending_ids()))
    assert log == []
    [approval] = phone.app.approvals.pending_ids()
    phone.app.approvals.resolve(approval, "deny", via="desktop")
    await phone.ch.wait_idle()
    assert log == []
    # /trust can't lift it from the phone
    await phone.say("/trust yes")
    chat = await phone.app.channels.store.chat("sms", PHONE)
    assert (await phone.app.store.get_session(chat["session_id"]))["untrusted"] == "text messages"
    assert "Texts can be faked" in phone.api.texts()[-1]


async def test_a_tasks_approval_is_only_answered_in_the_app(phone, llm, isolated_home):
    await phone.pair()
    llm.replies, llm.json_replies = [WRITE_A, "Saved one."], [dict(RESULT)]
    task_id, _ = await _task_needing_approval(phone.app)
    await until(lambda: "Approval needed" in phone.api.texts()[-1])
    text = phone.api.texts()[-1]
    assert "in the Sentient app" in text and "reply to this message" not in text and "Allow once" not in text
    for answer in ("once", "1", "always"):
        await phone.say(answer)
    await phone.app.tasks.drain()
    assert (await phone.app.tasks.get(task_id))["status"] == "waiting_for_user"
    assert not (isolated_home / "files" / "a.txt").exists()


async def test_the_next_text_answers_a_tasks_question(phone, llm):
    await phone.pair()
    llm.replies, llm.json_replies = [ASK_FLIGHT, "Done with the task."], [dict(RESULT)]
    task_id, _ = await _task_with_question(phone.app, "Book a flight to Goa")
    await until(lambda: "Which flight" in phone.api.texts()[-1])
    assert phone.api.texts()[-1].endswith(f"1. {FLIGHTS[0]}\n2. {FLIGHTS[1]}")
    chat = await phone.app.channels.store.chat("sms", PHONE)
    await until(lambda: phone.ch._last_sent.get(PHONE) is not None)
    for _ in range(200):  # the question is stored just after its text goes out
        if await phone.ch._asked(PHONE):
            break
        await asyncio.sleep(0.01)
    await phone.say("2")
    await phone.app.tasks.drain()
    assert (await phone.app.tasks.get(task_id))["status"] == "completed"
    assert _executor_answer(llm, 1) == FLIGHTS[1]
    assert chat["deliver"] is True


# ---------------------------------------------------------------------------- polling


async def test_each_text_is_read_once_and_old_ones_are_skipped(app, llm):
    fake = FakeTwilio()
    fake.text("from before Sentient was connected")
    with respx.mock(assert_all_called=False) as router:
        fake.mount(router)
        await app.channels.connect("sms", FIELDS)
        p = Phone(app, fake)
        await p.pair()
        got: list[str] = []
        p.ch.dispatch = lambda m: got.append(m["body"])
        stop = failed(401, 20003, "Authenticate")
        polls = iter([["one", "two"], [], ["three"]])

        async def between(_seconds: float) -> None:
            for body in next(polls, []):
                fake.text(body)
            if len(fake.polls) >= 7:
                fake.queue = [stop]

        p.ch.sleep = between
        await asyncio.wait_for(p.ch.run(), 30)
        assert got[-3:] == ["one", "two", "three"] and "from before Sentient was connected" not in got
        params = fake.polls[-1].url.params
        assert params["To"] == NUMBER and params["DateSent>"] and params["PageSize"] == "100"
        state = await app.channels.store.state("sms")
        assert state["status"] == "error" and "rejected the Auth Token" in state["error"]

        # a restart carries on where it was
        await app.channels.store.set_state("sms", status="connecting", error=None)
        got.clear()
        fake.text("four")
        before = len(fake.polls)

        async def end(_seconds: float) -> None:
            assert (await app.channels.store.state("sms"))["status"] == "connected"
            fake.queue = [stop]

        p.ch.sleep = end
        await asyncio.wait_for(p.ch.run(), 30)
        assert got == ["four"] and len(fake.polls) == before + 2


async def test_polling_waits_longer_while_twilio_is_unreachable(phone):
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)
        if len(waits) == 5:
            phone.api.queue = [failed(401, 20003, "Authenticate")]

    phone.ch.sleep = fake_sleep
    phone.api.queue = [httpx.ConnectError("offline"), failed(500, 20500, "Internal Server Error"),
                       httpx.Response(502, text="Bad Gateway")]
    statuses: list[str] = []
    async with phone.app.bus.subscribe() as q:
        await asyncio.wait_for(phone.ch.run(), 30)
        while not q.empty():
            e = q.get_nowait()
            if e["type"] == "channel.updated":
                statuses.append(e["data"]["status"])
    assert waits == [5.0, 10.0, 20.0, 5.0, 5.0]
    assert statuses == ["error", "connected", "error"]
