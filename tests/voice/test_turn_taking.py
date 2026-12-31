"""Turn-taking in voice conversations (#168)."""

from __future__ import annotations

import asyncio
import time

import pytest

from sentient.app import SentientApp
from sentient.voice.audio import pcm16_to_wav
from sentient.voice.session import VoiceSession
from sentient.voice.turns import Spoken, stops_mid_thought, what_was_it, without_echo, words
from tests.conftest import FakeProvider, tool_call
from tests.voice.conftest import SlowProvider, collect_until, frames, recv, silence, tone, types
from tests.voice.test_ws_voice import _speak, _start

PLAYING = words("The meeting with Ana is at three and the room is on the second floor")


@pytest.mark.parametrize("text, sound", [
    ("Mm-hmm.", "backchannel"), ("Uh-huh", "backchannel"), ("M-m-h-m.", "backchannel"), ("M.M. HUM", "backchannel"), ("Hum that song again", "user"), ("Yeah.", "backchannel"), ("Okay, right.", "backchannel"), ("Yeah, it's okay.", "backchannel"),
    ("I see.", "backchannel"), ("Thank you.", "backchannel"), ("", "nothing"), (" ... ", "nothing"),
    ("Stop.", "user"), ("No", "user"), ("Yeah, but not that one", "user"), ("Okay stop", "user"), ("what about the room", "user"),
    ("meeting with Anna is at three", "echo"), ("the second floor", "echo"), ("the sec and floor", "echo"), ("book the big room please", "user"),
])
def test_what_a_sound_over_a_reply_was(text, sound):
    assert what_was_it(text, PLAYING, asked=False) == sound


def test_yes_is_an_answer_after_a_question_but_not_when_it_is_an_echo():
    question = words("I need your approval to send this. Say yes or no.")
    assert what_was_it("Yeah.", PLAYING, asked=True) == "user"
    assert what_was_it("yes or no", question, asked=True) == "echo" == what_was_it("yes", question, asked=True)
    assert what_was_it("yes", [], asked=True) == "user"


def test_sentients_own_words_are_not_put_in_the_users_mouth():
    assert without_echo("The room is on the second floor. Wait, what about tomorrow?", PLAYING) == "Wait, what about tomorrow?"
    assert without_echo("What about the room?", PLAYING) == "What about the room?"


def test_the_users_own_words_stay_when_some_match_the_reply():
    for said in ("Book the room on the second floor for tomorrow", "Cancel the room on the second floor", "Is the room on the second floor?"):
        assert without_echo(said, PLAYING) == said


def test_a_stop_in_the_middle_of_an_echo_is_heard():
    heard = "is on the second floor stop and it has a big screen"
    playing = words("The room is on the second floor, and it has a big screen.")
    assert what_was_it(heard, playing, asked=False) == "user"
    assert without_echo(heard, playing) == "Stop."
    # its own "stop", or one misheard from "top", is still an echo
    assert what_was_it("the second floor stop", [*playing, "stop"], asked=False) == "echo"
    assert what_was_it("room is on the stop floor", ["room", "is", "on", "the", "top", "floor"], asked=False) == "echo"


@pytest.mark.parametrize("text, more", [
    ("Remind me to call Ana and", True), ("I want, um.", True), ("Tell me about...", True),
    ("What are you up to?", False), ("I think so.", False), ("What's that for", False), ("", False),
])
def test_a_sentence_that_goes_on(text, more):
    assert stops_mid_thought(text) is more


def test_what_is_playing_follows_the_clock():
    said = Spoken()
    said.add("", 0.2, 0.0)  # the chime
    assert not said.playing(0.1) and said.until == 0.2
    said.add("one two three four five six seven eight nine ten", 10.0, 0.0)
    said.add("Shall I book it?", 2.0, 0.0)
    assert said.until == pytest.approx(12.2) and said.playing(11) and not said.playing(12.3)
    assert "one" in said.words(1, 2) and "ten" not in said.words(1, 2) and "one" not in said.words(8, 9)
    assert "ten" in said.words(1, 2, whole=True) and "book" not in said.words(1, 2, whole=True)
    assert not said.asked(5) and said.asked(11)
    said.stop(5.2)
    assert not said.playing(5.3) and said.words(0, 60) == words("one two three four five")


# ----------------------------------------------------------------------------- over the socket
STORY = "The meeting with Ana is at three. The room is on the second floor."


@pytest.fixture
def playing(voice_client):
    """A conversation whose reply takes a long time to play, though all of it has been sent."""
    def make(stt_texts, reply=STORY, seconds=2.5, **kwargs):
        client = voice_client(replies=[reply, "It is noon."], stt_texts=stt_texts, **kwargs)

        async def long_wav(text, voice=None):
            client.tts.texts.append(text)
            return pcm16_to_wav(b"\x00\x00" * int(16000 * seconds), 16000)

        client.tts.synthesize = long_wav
        return client
    return make


def _quiet(ws) -> list:
    """Everything sent until the engine has nothing left to do."""
    time.sleep(0.4)
    ws.send_json({"type": "ping"})
    return collect_until(ws, lambda m: m["type"] == "pong")


@pytest.mark.parametrize("heard", ["Mm-hmm.", "yeah", "", "meeting with Ana is at three"])
def test_sounds_that_are_no_request_leave_the_reply_alone(playing, heard):
    client = playing([heard] * 6)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        _speak(ws, ms=500, tail_ms=900)
        after = _quiet(ws)
    assert not {"transcript", "audio_stop", "done"} & set(types(after))


def test_real_words_stop_what_is_still_playing_before_the_sentence_ends(playing):
    client = playing(["what about to", "what about tomorrow"])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        for f in frames(silence(200) + tone(600)):  # still talking
            ws.send_bytes(f)
        stop = collect_until(ws, lambda m: m["type"] == "audio_stop")[-1]
        assert stop["reason"] == "barge_in"
        for f in frames(tone(300) + silence(900)):
            ws.send_bytes(f)
        assert collect_until(ws, lambda m: m["type"] == "transcript")[-1]["text"] == "what about tomorrow"
        collect_until(ws, lambda m: m["type"] == "audio_end")


def test_yes_to_a_question_is_heard_while_it_is_still_playing(playing):
    client = playing(["Yeah.", "Yeah."], reply="The room is free. Shall I book it?", seconds=1.0)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "is the room free"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        time.sleep(1.1)  # the question is being played now
        _speak(ws, ms=400, tail_ms=900)
        assert collect_until(ws, lambda m: m["type"] == "transcript")[-1]["text"] == "Yeah."


def test_talking_on_while_the_first_part_is_transcribed_is_one_request(playing):
    client = playing(["Book the big room for me."] * 9)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        client.stt.delay = 0.6
        for f in frames(silence(200) + tone(600) + silence(800) + tone(300) + silence(900)):
            ws.send_bytes(f)
        collect_until(ws, lambda m: m["type"] == "transcript")
        rest = collect_until(ws, lambda m: m["type"] == "audio_end")
        time.sleep(0.8)
        after = _quiet(ws)
    assert "transcript" not in types(rest + after)
    sizes = [size for size, _ in client.stt.calls]
    assert sizes[-1] == max(sizes)  # the last one had both parts


def test_a_typed_request_wins_over_speech_that_came_before_it(playing):
    client = playing(["Book the big room for me."] * 9, seconds=1.0)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        client.stt.delay = 0.8
        _speak(ws, ms=400, tail_ms=900)
        ws.send_json({"type": "text", "text": "what time is it"})
        time.sleep(1.2)
        items = collect_until(ws, lambda m: m["type"] == "audio_end") + _quiet(ws)
    items = [m for m in items if isinstance(m, dict)]
    assert [m["text"] for m in items if m["type"] == "transcript"] == ["what time is it"]
    assert "audio_stop" not in types(items) and not any(m.get("interrupted") for m in items)


def test_a_pause_after_and_over_a_reply_is_not_the_end_either(playing):
    client = playing(["Remind me to call Ana and"] * 2 + ["Bob."] * 3, voice={"unfinished_wait_ms": 3000})
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        _speak(ws, ms=400, tail_ms=900)
        assert "transcript" not in types(_quiet(ws))
        client.stt.texts = ["Bob."]
        _speak(ws, ms=400, tail_ms=900)
        assert collect_until(ws, lambda m: m["type"] == "transcript")[-1]["text"] == "Remind me to call Ana and Bob."


def test_a_cough_does_not_cancel_the_request_being_worked_on(voice_client):
    llm = SlowProvider(replies=["This is a long story that keeps going and going. " * 3], chunk_delay=0.02)
    client = voice_client(llm=llm, stt_texts=[""])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me a story"})
        collect_until(ws, lambda m: m["type"] == "text_delta")
        _speak(ws, ms=400, tail_ms=900)
        done = collect_until(ws, lambda m: m["type"] == "done")[-1]
    assert not done.get("cancelled")


def test_an_echo_of_the_question_approves_nothing(playing):
    client = playing(["Say yes or no.", "Yes."], reply=[tool_call("current_datetime")], seconds=1.5, approvals="always")
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "what time is it"})
        collect_until(ws, lambda m: m["type"] == "audio")
        recv(ws)
        _speak(ws, ms=500, tail_ms=900)
        assert "approval.ack" not in types(_quiet(ws))
        time.sleep(3)  # the question has long been played
        _speak(ws, ms=500, tail_ms=900)
        assert collect_until(ws, lambda m: m["type"] == "approval.ack")[-1]["resolved"]
        rest = collect_until(ws, lambda m: m["type"] == "audio_end")
        assert not rest[-1].get("interrupted") and client.tts.texts[-1] == "It is noon."


def test_a_pause_after_and_is_not_the_end(voice_client):
    client = voice_client(stt_texts=["Remind me to call Ana and", "Bob."], voice={"unfinished_wait_ms": 3000})
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        _speak(ws, ms=500, tail_ms=900)
        assert "transcript" not in types(_quiet(ws))
        _speak(ws, ms=400, tail_ms=900)
        items = collect_until(ws, lambda m: m["type"] == "transcript")
        end = collect_until(ws, lambda m: m["type"] == "audio_end")[-1]
    assert items[-1]["text"] == "Remind me to call Ana and Bob." and "done" not in types(items)
    assert end["metrics"]["wait_ms"] == 700 and end["metrics"]["first_audio_ms"] >= 0


def test_nothing_more_after_and_goes_ahead(voice_client):
    client = voice_client(stt_texts=["Call Ana and"], voice={"unfinished_wait_ms": 200})
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        _speak(ws, ms=500, tail_ms=900)
        assert collect_until(ws, lambda m: m["type"] == "transcript")[-1]["text"] == "Call Ana and"


def test_a_pause_shorter_than_the_setting_does_not_end_the_turn(voice_client):
    client = voice_client(stt_texts=["one request"], voice={"vad_silence_ms": 1200})
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        for f in frames(silence(200) + tone(500) + silence(1000) + tone(500) + silence(1400)):
            ws.send_bytes(f)
        collect_until(ws, lambda m: m["type"] == "audio_end")
    assert len(client.stt.calls) == 1


def _saved(client, session_id: str) -> list[str]:
    """What the user asked in a chat, once nothing is running any more."""
    asked: list[str] = []
    for _ in range(40):
        rows = client.get(f"/api/sessions/{session_id}/messages").json()
        rows = rows if isinstance(rows, list) else rows["messages"]
        asked = [m["content"] for m in rows if m["role"] == "user"]
        if len(asked) > 1 and rows[-1]["role"] == "assistant":
            break
        time.sleep(0.1)
    return asked


def test_a_noise_that_began_before_the_reply_does_not_stop_it(voice_client):
    llm = SlowProvider(replies=["The meeting is at three. " * 6], chunk_delay=0.03)
    client = voice_client(llm=llm, stt_texts=[""] * 9)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        for f in frames(silence(200) + tone(200)):
            ws.send_bytes(f)
        ws.send_json({"type": "text", "text": "tell me about today"})
        items = collect_until(ws, lambda m: m["type"] == "audio")
        for f in frames(tone(700) + silence(900)):
            ws.send_bytes(f)
        items += collect_until(ws, lambda m: m["type"] == "audio_end") + _quiet(ws)
    assert "audio_stop" not in types(items) and not any(isinstance(m, dict) and m.get("interrupted") for m in items)


def test_a_typed_request_that_comes_while_the_reply_is_stopped_wins(playing, monkeypatch):
    client = playing(["Book the big room for me."] * 9)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        (session,) = client.core.voice.sessions
        monkeypatch.setattr(session, "_look_who_is_talking", lambda: None)
        cut_in = session._cut_in

        async def slow_cut_in():
            await cut_in()
            await session._begin(None, text="what time is it")

        monkeypatch.setattr(session, "_cut_in", slow_cut_in)
        _speak(ws, ms=400, tail_ms=900)
        items = collect_until(ws, lambda m: m["type"] == "audio_end") + _quiet(ws)
    assert [m["text"] for m in items if isinstance(m, dict) and m["type"] == "transcript"] == ["what time is it"]


def test_speech_from_the_conversation_before_is_not_asked_in_a_new_one(playing):
    client = playing(["Book the big room for me."] * 9)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        client.stt.delay = 0.6
        _speak(ws, ms=400, tail_ms=900)
        ws.send_json({"type": "start", "sample_rate": 16000})
        collect_until(ws, lambda m: m["type"] == "ready")
        time.sleep(1)
        assert "transcript" not in types(_quiet(ws))


@pytest.mark.parametrize("unfinished", [False, True])
def test_a_request_over_a_reply_is_saved_when_the_socket_drops(playing, unfinished):
    said = "Remind me to call Ana and" if unfinished else "Book the big room for me."
    client = playing([said] * 9, voice={"unfinished_wait_ms": 300})
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        ready = _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        client.stt.delay = 0.0 if unfinished else 0.6
        _speak(ws, ms=400, tail_ms=900)
        if unfinished:  # and the next breath began, but its end never comes
            collect_until(ws, lambda m: m["type"] == "voice_state" or m.get("state") == "listening" or m["type"] == "audio_stop")
            for f in frames(tone(300)):
                ws.send_bytes(f)
        ws.send_json({"type": "ping"})
        collect_until(ws, lambda m: m["type"] == "pong")
    assert _saved(client, ready["session_id"]) == ["tell me about today", said]


def test_a_first_word_nobody_could_place_is_kept(playing, monkeypatch):
    client = playing(["Don't", "book the big", "book the big room for me today"] + ["Don't book the big room"] * 9, seconds=6)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio_end")
        (session,) = client.core.voice.sessions
        real, clear = session._sound, []  # nothing is clear until four seconds in, then everything is

        def sound(text, began):
            clear.extend([True] if session.vad.voiced_ms >= 4000 else [])
            return real(text, began) if clear else "nothing"

        monkeypatch.setattr(session, "_sound", sound)
        for f in frames(silence(200) + tone(4600) + silence(900)):
            ws.send_bytes(f)
            time.sleep(0.001)
        collect_until(ws, lambda m: m["type"] == "transcript")
    assert max(size for size, _ in client.stt.calls) / 32 >= 4600  # the whole breath, not only its last three seconds


async def test_two_requests_at_once_leave_one_turn_and_the_newer_one(config, isolated_home):
    core = SentientApp(config, llm=FakeProvider(replies=["Hello."]), db_path=isolated_home / "voice.db", enable_background=False)

    async def nowhere(_):
        pass

    session = VoiceSession(core.voice, nowhere, nowhere)
    ran, ended = [], []

    async def pipeline(pcm, text, *_):
        ran.append(text)
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.05)  # ending takes a moment
            ended.append(text)

    session._pipeline = pipeline
    await session._begin(None, text="first")
    await asyncio.sleep(0)
    await asyncio.gather(*(session._begin(None, text=t) for t in ("second", "third")))
    await asyncio.sleep(0)
    assert ran == ["first", "third"] and ended == ["first"]
    await session._cancel_turn()
    assert ended == ["first", "third"]


async def test_a_request_from_before_a_new_start_does_not_begin_after_it(config, isolated_home):
    core = SentientApp(config, llm=FakeProvider(replies=["Hello."]), db_path=isolated_home / "voice.db", enable_background=False)
    await core.store.open()

    async def nowhere(_):
        pass

    session = VoiceSession(core.voice, nowhere, nowhere)
    ran = []

    async def pipeline(pcm, text, *_):
        ran.append(text)
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.05)

    session._pipeline = pipeline
    await session._begin(None, text="first")
    await asyncio.sleep(0)
    asked = session._next_request()
    waiting = asyncio.create_task(session._begin(None, text="said before", request=asked))
    await asyncio.sleep(0)  # it waits for the first turn to end
    await session.start({"type": "start", "sample_rate": 16000})
    await waiting
    await asyncio.sleep(0)
    await core.store.close()
    assert ran == ["first"] and session._turn is None


def test_a_new_start_does_not_leave_the_reply_before_it_sounding(voice_client):
    llm = SlowProvider(replies=["The meeting is at three. " * 6, "Done."], chunk_delay=0.05)
    client = voice_client(llm=llm, stt_texts=["yeah"] * 9)

    async def long_wav(text, voice=None):
        return pcm16_to_wav(b"\x00\x00" * 16000 * 8, 16000)

    client.tts.synthesize = long_wav
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "tell me about today"})
        collect_until(ws, lambda m: m["type"] == "audio")
        ws.send_json({"type": "start", "sample_rate": 16000})
        collect_until(ws, lambda m: m["type"] == "ready")
        _speak(ws, ms=400, tail_ms=900)
        heard = collect_until(ws, lambda m: m["type"] in ("transcript", "done"))[-1]
    assert heard["text"] == "yeah"


@pytest.mark.parametrize("running", [True, False])
async def test_a_new_start_forgets_only_a_reply_it_cut_off(config, isolated_home, running):
    core = SentientApp(config, llm=FakeProvider(replies=["Hello."]), db_path=isolated_home / "voice.db", enable_background=False)
    await core.store.open()

    async def nowhere(_):
        pass

    session = VoiceSession(core.voice, nowhere, nowhere)
    session._turn = asyncio.create_task(asyncio.sleep(30 if running else 0))
    await asyncio.sleep(0.01)
    session._spoken.add("Shall I send it to Priya?", 20.0, time.monotonic())
    session.state = "listening"  # it waits for a yes while the question is still playing
    await session.start({"type": "start", "sample_rate": 16000})
    await core.store.close()
    assert session._spoken.playing(time.monotonic()) is not running
