"""Meeting notes (#160): two streams to a transcript, a transcript to notes, and nothing kept but text."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from sentient.agent.toolselect import ToolSelector
from sentient.app import SentientApp
from sentient.gateway.app import create_app
from sentient.meetings import MeetingError, notes
from sentient.meetings import service as meetings
from sentient.store import Store
from sentient.tools.base import MEMORY_TOOLS
from sentient.voice.base import VoiceError
from tests.conftest import FakeProvider
from tests.voice.conftest import FakeSTT, tone

NOTES = {
    "title": "Launch plan", "summary": "They agreed on the launch date.",
    "decisions": ["Launch on Tuesday", "Buy a helicopter for the office"],
    "actions": [
        {"what": "Send Priya the price list", "who": "you", "due": "Friday"},
        {"what": "Book the venue", "who": "Zoltan", "due": "next Christmas"},
        {"what": "Paint the kitchen green", "who": "", "due": ""},
    ],
}
SAID = ["Let's launch on Tuesday then.", "I'll send Priya the price list by Friday.", "Great, and I will book the venue."]


def quiet(ms: int) -> bytes:
    return b"\0\0" * (16 * ms)


@pytest.fixture
async def app(config):
    llm = FakeProvider()
    core = SentientApp(config, llm=llm, enable_background=False)
    await core.start()
    core.fake = llm
    yield core
    await core.stop()


def hears(app, *texts: str) -> FakeSTT:
    stt = FakeSTT(list(texts))
    app.voice.use_providers(stt=stt)
    return stt


async def settled(app, meeting_id: str) -> dict:
    for _ in range(300):
        meeting = await app.meetings.get(meeting_id)
        if meeting["status"] in ("ready", "stopped") and meeting_id not in app.meetings._finishing:
            return meeting
        await asyncio.sleep(0.01)
    raise AssertionError(f"still {meeting['status']}")


async def record(app, *, title: str = "") -> str:
    """Others speak, you answer, others again: one second each with a pause after it."""
    meeting = await app.meetings.begin(title)
    mid = meeting["id"]
    for track, at in (("others", 0), ("you", 3000), ("others", 6000)):
        await app.meetings.add_audio(mid, track, at, tone(1000) + quiet(1500))
    return mid


async def test_a_meeting_becomes_a_transcript_with_who_said_what_and_checked_notes(app):
    hears(app, *SAID)
    app.fake.json_replies.append(NOTES)
    mid = await record(app)
    assert app.sensors.state()["active"][0]["purpose"] == "Recording a meeting"
    await app.meetings.end(mid)
    assert not app.sensors.state()["mic"]

    meeting = await settled(app, mid)
    assert meeting["status"] == "ready" and meeting["title"] == "Launch plan"
    assert [(ln["track"], ln["text"]) for ln in meeting["lines"]] == list(zip(("others", "you", "others"), SAID, strict=True))
    assert [ln["at_ms"] for ln in meeting["lines"]] == pytest.approx([0, 3000, 6000], abs=400)
    # nobody said helicopter or kitchen; Zoltan and Christmas were made up
    assert meeting["decisions"] == ["Launch on Tuesday"]
    assert meeting["actions"] == [
        {"what": "Send Priya the price list", "who": "You", "due": "Friday", "task_id": None},
        {"what": "Book the venue", "who": "", "due": "", "task_id": None},
    ]
    asked = app.fake.calls[-1]["messages"][1]["content"]
    assert "outside content" in asked and "You: I'll send Priya" in asked
    notice = await app.store.fetchone("SELECT body FROM notifications")
    assert notice["body"] == 'The notes of "Launch plan" are ready. 2 action items to look at.'


async def test_only_one_recording_and_audio_after_the_end_is_refused(app):
    hears(app)
    mid = (await app.meetings.begin())["id"]
    with pytest.raises(MeetingError) as busy:
        await app.meetings.begin()
    assert busy.value.status == 409
    await app.meetings.end(mid)
    await app.meetings.end(mid)  # pressing Stop twice is fine
    with pytest.raises(MeetingError) as late:
        await app.meetings.add_audio(mid, "you", 0, tone(100))
    assert late.value.status == 409
    assert (await settled(app, mid))["error"] == "Nobody was heard in this recording."


async def test_turn_off_in_the_title_bar_ends_the_recording_and_writes_the_notes(app):
    hears(app, *SAID)
    app.fake.json_replies.append(NOTES)
    mid = await record(app)
    assert (await app.sensors.stop())["stopped"] == [f"meeting:{mid}"]
    assert (await settled(app, mid))["status"] == "ready"


async def test_stop_everything_turns_the_microphone_off_and_writes_nothing_more(app):
    hears(app, *SAID)
    mid = await record(app)
    await app.stop_all()
    assert app.meetings.recording is None and not app.sensors.state()["mic"]
    meeting = await app.meetings.get(mid)
    assert meeting["status"] == "stopped" and meeting["error"] == meetings.STOPPED and meeting["ended_at"]
    assert not [c for c in app.fake.calls if c.get("json")]
    with pytest.raises(MeetingError):
        await app.meetings.begin()


async def test_a_client_that_went_away_ends_the_recording(app, monkeypatch):
    hears(app, *SAID)
    app.fake.json_replies.append(NOTES)
    mid = await record(app)
    await app.meetings._check_recording()
    assert app.meetings.recording is not None
    monkeypatch.setattr(meetings, "SILENT_CLIENT_S", -1)
    await app.meetings._check_recording()
    assert app.meetings.recording is None
    assert (await settled(app, mid))["status"] == "ready"


async def test_speech_that_cannot_be_written_down_is_counted_and_the_rest_is_kept(app):
    class Flaky(FakeSTT):
        async def transcribe(self, pcm16, sample_rate):
            text = await super().transcribe(pcm16, sample_rate)
            if text == "broken":
                raise VoiceError("The speech model isn't installed.")
            return text

    app.voice.use_providers(stt=Flaky(["broken", *SAID[1:]]))
    app.fake.json_replies.append(NOTES)
    mid = await record(app)
    await app.meetings.end(mid)
    meeting = await settled(app, mid)
    assert meeting["status"] == "ready" and len(meeting["lines"]) == 2
    assert meeting["missed_seconds"] >= 1 and meeting["error"] == "The speech model isn't installed."


async def test_a_model_that_fails_leaves_the_transcript_and_the_notes_can_be_written_again(app, monkeypatch):
    hears(app, *SAID)
    real = app.fake.complete_json

    async def fails(*args, **kwargs):
        raise RuntimeError("connection refused at 10.0.0.1")

    monkeypatch.setattr(app.fake, "complete_json", fails)
    mid = await record(app)
    await app.meetings.end(mid)
    meeting = await settled(app, mid)
    assert meeting["status"] == "stopped" and len(meeting["lines"]) == 3
    assert meeting["error"] == "The notes couldn't be written. The model didn't answer."

    monkeypatch.setattr(app.fake, "complete_json", real)
    app.fake.json_replies.append(NOTES)
    await app.meetings.write_again(mid)
    meeting = await settled(app, mid)
    assert meeting["status"] == "ready" and meeting["error"] is None


async def test_a_name_the_user_gave_stays(app):
    hears(app, *SAID)
    app.fake.json_replies.append(NOTES)
    mid = await record(app, title="Weekly with Priya")
    await app.meetings.end(mid)
    assert (await settled(app, mid))["title"] == "Weekly with Priya"


async def test_after_a_restart_an_unfinished_meeting_keeps_its_text(config):
    store = await Store().open()
    await store.execute("INSERT INTO meetings(id, status, started_at) VALUES('m1', 'recording', '2026-12-31T10:00:00+00:00')")
    await store.execute("INSERT INTO meeting_lines(meeting_id, track, at_ms, end_ms, text) VALUES('m1','you',0,900,'Hello there.')")
    await store.close()
    core = SentientApp(config, llm=FakeProvider(), enable_background=False)
    await core.start()
    try:
        meeting = await core.meetings.get("m1")
        assert meeting["status"] == "stopped" and "closed before" in meeting["error"] and len(meeting["lines"]) == 1
    finally:
        await core.stop()


async def test_a_task_from_an_action_item_waits_for_approval_and_counts_as_outside_words(app):
    hears(app, *SAID)
    app.fake.json_replies.append(NOTES)
    app.config.tasks.require_plan_approval = False  # even then
    mid = await record(app)
    await app.meetings.end(mid)
    await settled(app, mid)
    app.fake.json_replies.append({"name": "Send the price list", "plan": [{"tool": "gmail", "description": "Send it"}]})
    task = await app.meetings.make_task(mid, 0)
    for _ in range(300):
        got = await app.tasks.get(task["task_id"])
        if got["status"] != "planning":
            break
        await asyncio.sleep(0.01)
    assert got["status"] == "approval_pending"
    from sentient.tasks import mcp_tasks
    assert mcp_tasks.is_mcp_task(got)
    assert (await app.meetings.get(mid))["actions"][0]["task_id"] == task["task_id"]
    with pytest.raises(MeetingError) as again:
        await app.meetings.make_task(mid, 0)
    assert again.value.status == 409
    with pytest.raises(MeetingError):
        await app.meetings.make_task(mid, 9)


async def test_the_tools_are_there_once_there_is_a_meeting_and_find_it(app):
    assert app.registry.get("meeting_search") is None
    hears(app, *SAID)
    app.fake.json_replies.append(NOTES)
    mid = await record(app)
    await app.meetings.end(mid)
    await settled(app, mid)
    assert {"meeting_search", "meeting_read"} <= MEMORY_TOOLS  # a chat with memory off doesn't read them
    assert app.registry.get("meeting_search").untrusted_output
    found = await app.meetings.search("what did Priya and I agree")
    assert found[0]["id"] == mid and "price list" in found[0]["said"]
    assert await app.meetings.search("submarine") == []
    assert (await app.meetings.search(""))[0]["id"] == mid
    offered = await ToolSelector(app.agent).select(
        "what did we agree in the meeting with Priya?", model="ollama_chat/qwen3:8b")
    assert "meeting_search" in offered

    assert await app.meetings.remove(mid)
    assert app.registry.get("meeting_search") is None
    assert not await app.store.fetchall("SELECT * FROM meeting_lines")


async def test_removing_a_meeting_while_it_is_recorded_turns_the_microphone_off(app):
    hears(app, *SAID)
    mid = await record(app)
    assert await app.meetings.remove(mid)
    assert app.meetings.recording is None and not app.sensors.state()["mic"]


async def test_over_http(app, monkeypatch):
    hears(app, *SAID)
    app.fake.json_replies.append(NOTES)
    api = create_app(app)
    transport = httpx.ASGITransport(app=api)
    monkeypatch.setattr(api.state, "sentient", app, raising=False)
    monkeypatch.setattr(api.state, "token", "t", raising=False)
    headers = {"Authorization": "Bearer t"}
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1", headers=headers) as http:
        begun = await http.post("/api/meetings", json={"others": False})
        assert begun.status_code == 201 and begun.json()["others"] is False
        mid = begun.json()["id"]
        assert (await http.post("/api/meetings", json={})).status_code == 409
        url = f"/api/meetings/{mid}/audio"
        for at in (0, 3000):
            r = await http.post(url, params={"track": "you", "at_ms": at}, content=tone(1000) + quiet(1500))
            assert r.json() == {"recording": True}
        assert (await http.post(url, params={"track": "them", "at_ms": 0}, content=b"")).status_code == 400
        assert (await http.get("/api/meetings")).json()["recording"] == mid
        assert (await http.get("/api/meetings")).json()["notes_model"].keys() == {"model", "here"}
        assert (await http.post(f"/api/meetings/{mid}/stop")).status_code == 200
        assert (await http.post(url, params={"track": "you", "at_ms": 6000}, content=tone(100))).status_code == 409
        await settled(app, mid)
        assert (await http.patch(f"/api/meetings/{mid}", json={"title": "Launch"})).json()["title"] == "Launch"
        assert len((await http.get(f"/api/meetings/{mid}")).json()["lines"]) == 2
        assert (await http.delete(f"/api/meetings/{mid}")).json() == {"removed": True}
        assert (await http.get(f"/api/meetings/{mid}")).status_code == 404


def line(track: str, at: int, text: str) -> dict:
    return {"id": at, "track": track, "at_ms": at, "end_ms": at + 2000, "text": text}


def test_the_call_heard_again_through_the_microphone_is_dropped():
    theirs = line("others", 1000, "We should move the launch to the first week of March.")
    echo = line("you", 1200, "We should move the launch to the first week in March")
    answer = line("you", 4000, "Yes, that works for me and I will tell the printer.")
    later = line("you", 60_000, "We should move the launch to the first week of March.")  # you, repeating it later
    short = line("you", 1500, "The first week?")
    kept, echoes = notes.drop_echoes([theirs, echo, short, answer, later])
    assert echoes == [echo] and kept == [theirs, short, answer, later]


async def test_a_long_meeting_is_read_in_parts_and_loses_no_action_item(config):
    lines = [line("others", i, f"Topic {i}: somebody talks about budget item number {i} at length.") for i in range(300)]
    lines[3]["text"] = "Priya will order the chairs."
    lines[290]["text"] = "Omar will call the bank."
    llm = FakeProvider()
    llm.model_for = lambda role: "ollama_chat/qwen3:8b"

    async def reply(role, messages, *, model=None):
        text = messages[1]["content"]
        if "Part 1:" in text:
            return {"title": "Budget", "summary": "All of it."}
        said = {"Priya": "order the chairs", "Omar": "call the bank"}
        return {"summary": "A part.", "actions": [{"what": w, "who": n} for n, w in said.items() if w in text]}

    llm.complete_json = reply
    found = await notes.write_notes(llm, lines)
    assert found["summary"] == "All of it." and [a["who"] for a in found["actions"]] == ["Priya", "Omar"]


async def test_with_one_microphone_nobodys_promise_is_put_on_the_user(app):
    hears(app, "I will send the price list on Friday.", "Maya, can you book the room?", "Talk to you next week, Priya.")
    app.fake.json_replies.append({"title": "Prices", "summary": "Prices.", "actions": [
        {"what": "Send the price list", "who": "You", "due": "Friday"}, {"what": "Book the room", "who": "Priya"}]})
    mid = (await app.meetings.begin(others=False))["id"]
    for at in (0, 3000, 6000):
        await app.meetings.add_audio(mid, "you", at, tone(1000) + quiet(1500))
    await app.meetings.end(mid)
    meeting = await settled(app, mid)
    assert [(a["what"], a["who"]) for a in meeting["actions"]] == [("Send the price list", ""), ("Book the room", "")]
    asked = str(next(c for c in app.fake.calls if c.get("json"))["messages"])
    assert "One microphone" in asked and "You:" not in asked and "Others:" not in asked
    assert (await app.meetings.search("price"))[0]["said"] == "I will send the price list on Friday."
    said = "Maya, can you book the room?"
    book = {"actions": [{"what": "Book the room", "who": "You"}]}
    assert notes.read_part(book, said, "Maya Rao", others=False)["actions"][0]["who"] == "You"
    assert notes.read_part(book, "Can you book the room?", "Maya Rao", others=False)["actions"][0]["who"] == ""


@pytest.mark.parametrize("item, said, ok", [
    ("Send the contract", "I will be sending the contract tonight", True),
    ("Buy a boat", "I will be sending the contract tonight", False),
    ("合同发给李雷", "我今天把合同发给李雷", True),
    ("买一条船吧", "我今天把合同发给李雷", False),
])
def test_only_what_was_said_counts(item, said, ok):
    assert notes.grounded(item, said) is ok


def test_an_odd_answer_from_the_model_is_not_an_error():
    assert notes.read_part("nonsense", "x")["actions"] == []
    got = notes.read_part({"actions": ["send the contract", 5, None], "decisions": "no"}, "send the contract", "Maya Rao")
    assert [a["what"] for a in got["actions"]] == ["send the contract"] and got["decisions"] == []
