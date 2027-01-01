"""Spoken translation (#187): two languages, one session, captions on the phone, nothing saved."""

from __future__ import annotations

import asyncio

import httpx
import pytest
import respx

from sentient.app import SentientApp
from sentient.speech import engines
from sentient.voice import interpreter
from sentient.voice.interpreter import (
    Pair,
    asked_to_start,
    asked_to_stop,
    by_letters,
    language,
    make_pair,
    voice_for,
)
from sentient.voice.session import VoiceSession
from sentient.voice.stt import DeepgramSTT, ElevenLabsSTT, OpenAISTT
from tests.conftest import FakeProvider
from tests.nodes.conftest import hello, pair_device
from tests.voice.conftest import SlowProvider, collect_until, frames, silence, tone

ES = Pair("en", "es")
VOICES = [{"id": "zira", "name": "Microsoft Zira Desktop - English (United States)", "language": "409"},
          {"id": "helena", "name": "Microsoft Helena Desktop - Spanish (Spain)", "language": "c0a"}]


@pytest.mark.parametrize(("said", "pair"), [
    ("Translate to Spanish.", ES),
    ("Please start translating between English and Spanish", ES),
    ("Can you translate from Spanish to English, please?", ES),
    ("Be my interpreter for Hindi", None),
    ("Translate for me into Japanese", Pair("en", "ja")),
    ("Translate between French and German", Pair("fr", "de")),
    ("Translate good morning to Spanish", None),  # for the assistant
    ("Translate to Spanish: where is the station?", None),
    ("How do I translate to Spanish", None),
    ("Translate to English", None),  # that is the user's own
])
def test_asking_for_a_translation(said, pair):
    assert asked_to_start(said, "en-US") == pair


def test_asking_to_stop():
    assert all(asked_to_stop(t) for t in ("Stop translating.", "Please stop the translation", "You can stop translating now"))
    assert not any(asked_to_stop(t) for t in ("Stop.", "Stop translating that and help me", "Don't stop translating"))


def test_language_names_and_codes():
    assert [language(x) for x in ("es", "es-MX", "spa", "Spanish", "cmn", "xx", None)] == ["es", "es", "es", "es", "zh", None, None]
    assert make_pair("en", "en-GB") is None and make_pair("en", "klingon") is None


def test_letters_tell_languages_apart():
    assert by_letters("कितना किराया लगेगा?", Pair("en", "hi")) == "hi"
    assert by_letters("How much is it?", Pair("en", "hi")) == "en"
    assert by_letters("この席は空いていますか", Pair("zh", "ja")) == "ja" and by_letters("東京駅", Pair("zh", "ja")) is None
    assert by_letters("¿Cuánto cuesta?", ES) is None and by_letters("किती", Pair("hi", "mr")) is None


async def test_the_model_decides_when_letters_cannot():
    llm = FakeProvider()
    llm.text_replies = ["Spanish.", "no idea"]
    assert await interpreter.which(llm, "¿Cuánto cuesta?", ES) == "es"
    assert await interpreter.which(llm, "Taxi", ES) == "en"


def test_a_voice_for_the_language():
    assert voice_for(VOICES, "es") == "helena" and voice_for(VOICES, "en") == "zira" and voice_for(VOICES, "fr") is None
    assert voice_for([{"id": "ff", "name": "Siwis", "language": "fr-FR"}], "fr") == "ff"


def test_whisper_picks_one_of_the_two():
    class Segment:
        text, no_speech_prob, avg_logprob = " Hola", 0.0, 0.0

    class Model:
        def detect_language(self, audio):
            return "pt", 0.6, [("pt", 0.6), ("es", 0.3), ("en", 0.1)]

        def transcribe(self, audio, *, language, **kwargs):
            self.language = language
            return [Segment()], None

    model = Model()
    assert engines.run_whisper_in(model, object(), ["en", "es"], 1) == ("Hola", "es") and model.language == "es"


@respx.mock
async def test_cloud_recognisers_say_what_they_heard(monkeypatch):
    for key in ("OPENAI_API_KEY", "DEEPGRAM_API_KEY", "ELEVENLABS_API_KEY"):
        monkeypatch.setenv(key, "k")
    openai = respx.post("https://api.openai.com/v1/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hola", "language": "spanish"}))
    respx.post("https://api.deepgram.com/v1/listen").mock(return_value=httpx.Response(200, json={
        "results": {"channels": [{"detected_language": "es", "alternatives": [{"transcript": "hola"}]}]}}))
    respx.post("https://api.elevenlabs.io/v1/speech-to-text").mock(
        return_value=httpx.Response(200, json={"text": "hola", "language_code": "spa"}))
    for stt in (OpenAISTT("", "en"), DeepgramSTT("", "en"), ElevenLabsSTT("", "en")):
        text, code = await stt.transcribe_in(tone(500), 16000, ["en", "es"])
        assert (text, language(code)) == ("hola", "es")
    assert b"verbose_json" in openai.calls.last.request.content and b'name="language"' not in openai.calls.last.request.content
    await OpenAISTT("gpt-4o-transcribe", "en").transcribe_in(tone(500), 16000, ["en", "es"])
    assert b"verbose_json" not in openai.calls.last.request.content


# ------------------------------------------------------------------ the whole conversation
def interpreted(client, said, translations):
    """The recogniser hears ``said`` [(text, language)], and the model answers with ``translations``."""
    client.core.llm.text_replies = translations

    async def transcribe_in(pcm, rate, languages):
        return said.pop(0)

    async def voices():
        return VOICES

    client.stt.transcribe_in, client.tts.voices = transcribe_in, voices


def speak(ws):
    for f in frames(tone(500) + silence(900)):
        ws.send_bytes(f)


def line(ws):
    """Everything up to the end of one translated sentence."""
    got = collect_until(ws, lambda m: m.get("type") == "state" and m["state"] == "listening")
    return next((m for m in got if isinstance(m, dict) and m["type"] == "translation"), None), got


def begin(ws, **more):
    ws.send_json({"type": "start", "sample_rate": 16000, **more})
    collect_until(ws, lambda m: m.get("type") == "state")


def test_two_people_two_languages(voice_client):
    client = voice_client()
    interpreted(client, [("The second on the left.", "en"), ("Muchas gracias.", "es")], ["La segunda a la izquierda.", "Thank you very much."])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        ws.send_json({"type": "translate", "languages": ["en", "es"]})
        on = collect_until(ws, lambda m: m.get("type") == "translating")[-1]
        assert on["on"] and on["languages"] == ["en", "es"]
        speak(ws)
        first, got = line(ws)
        assert (first["from"], first["to"], first["translation"]) == ("en", "es", "La segunda a la izquierda.")
        assert "note" not in first and [m for m in got if isinstance(m, bytes)]
        speak(ws)
        second, _ = line(ws)
        assert (second["from"], second["to"], second["translation"]) == ("es", "en", "Thank you very much.")
        ws.send_json({"type": "translate", "off": True})
        assert not collect_until(ws, lambda m: m.get("type") == "translating")[-1]["on"]
        ws.send_json({"type": "stop"})
    assert client.tts.voices_used == ["helena", "zira"]
    asked = client.core.llm.text_calls[0]
    assert asked["role"] == "voice" and "from English into Spanish" in asked["messages"][0]["content"]
    saved = client.portal.call(client.core.store.fetchall, "SELECT * FROM messages")
    assert saved == []


def test_by_voice_from_start_to_stop(voice_client):
    client = voice_client(stt_texts=["Translate to Spanish.", "What time is it?"])
    interpreted(client, [("Hello.", "en"), ("Stop translating.", "en")], ["Hola."])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        speak(ws)
        got = collect_until(ws, lambda m: m.get("type") == "audio_end")
        assert any(m["type"] == "translating" and m["on"] for m in got if isinstance(m, dict))
        speak(ws)
        assert collect_until(ws, lambda m: m.get("type") == "translation")[-1]["translation"] == "Hola."
        collect_until(ws, lambda m: m.get("type") == "state" and m["state"] == "listening")
        speak(ws)
        assert not collect_until(ws, lambda m: m.get("type") == "translating")[-1]["on"]
        ws.send_json({"type": "stop"})
    assert client.tts.texts[0].startswith("Translating between English and Spanish.")
    assert client.tts.texts[-1] == "I stopped translating."


def test_no_voice_for_the_language_still_shows_it(voice_client):
    client = voice_client()
    interpreted(client, [("Where is the station?", "en")], ["Où est la gare ?"])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        ws.send_json({"type": "translate", "languages": ["en", "fr"]})
        collect_until(ws, lambda m: m.get("type") == "translating")
        speak(ws)
        shown, got = line(ws)
        assert shown["translation"] == "Où est la gare ?" and "No voice here speaks French" in shown["note"]
        assert not [m for m in got if isinstance(m, bytes)]
        ws.send_json({"type": "translate", "languages": ["en", "en"]})
        assert "two different languages" in collect_until(ws, lambda m: m.get("type") == "error")[-1]["message"]


def test_its_own_voice_is_not_translated_back(voice_client):
    client = voice_client()
    interpreted(client, [("The second street on the left.", "en"), ("La segunda calle a la izquierda", "es"), ("Gracias", "es")], ["La segunda calle a la izquierda."])
    client.core.llm.text_replies.append("Thanks")
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        ws.send_json({"type": "translate", "languages": ["en", "es"]})
        collect_until(ws, lambda m: m.get("type") == "translating")
        speak(ws)
        assert line(ws)[0] is not None
        speak(ws)
        assert line(ws)[0] is None
        speak(ws)
        assert line(ws)[0]["translation"] == "Thanks"


def test_the_phone_shows_what_the_glasses_translate_and_can_stop_it(voice_client, config):
    config.nodes.enabled = True
    client = voice_client()
    interpreted(client, [("The second on the left.", "en")], ["La segunda a la izquierda."])
    client.api_headers = {"Authorization": client.headers.pop("Authorization")}
    _, phone = pair_device(client)
    _, glasses = pair_device(client, kind="glasses", name="My glasses")
    with client.websocket_connect("/ws/node") as page:
        page.send_json(hello(token=phone, kind="phone", subscribe=["captions"]))
        assert page.receive_json()["type"] == "welcome"
        with client.websocket_connect(f"/ws/voice?node_token={glasses}") as ws:
            begin(ws, channel="glasses", audio_format="pcm16", mode="wake")
            ws.send_json({"type": "translate", "languages": ["en", "es"]})
            speak(ws)
            on, said = page.receive_json(), page.receive_json()
            assert on["type"] == "captions" and on["on"] and on["device"] == "My glasses" and on["languages"] == ["en", "es"]
            assert said["line"]["text"] == "The second on the left." and said["line"]["translation"] == "La segunda a la izquierda."
            page.send_json({"type": "stop_translation", "id": on["id"]})
            assert page.receive_json()["on"] is False
            assert not collect_until(ws, lambda m: m.get("type") == "translating" and not m["on"])[-1]["on"]


def test_times_go_out_in_digits_and_a_lost_one_is_pointed_out(voice_client):
    client = voice_client()
    interpreted(client, [("The train leaves at a quarter to nine.", "en"), ("Be there at half past seven.", "en")],
                ["El tren sale a las nueve y cuarto.", "El tren sale a las 8:45.", "Esté allí pronto.", "Esté allí."])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        ws.send_json({"type": "translate", "languages": ["en", "es"]})
        lines = []
        for _ in range(2):
            speak(ws)
            lines.append(collect_until(ws, lambda m: m.get("type") == "translation")[-1])
            collect_until(ws, lambda m: m.get("type") == "state" and m["state"] == "listening")
        ws.send_json({"type": "stop"})
    assert lines[0]["translation"] == "El tren sale a las 8:45." and "note" not in lines[0]  # asked again, and then right
    assert lines[0]["text"] == "The train leaves at a quarter to nine."
    assert lines[1]["translation"] == "Esté allí pronto." and lines[1]["note"] == "Check this one: it may not say 7:30."
    asked = client.core.llm.text_calls
    assert asked[0]["messages"][1]["content"] == "The train leaves at 8:45." and "8:45" in asked[1]["messages"][0]["content"]


def until_listening(ws):
    return collect_until(ws, lambda m: m.get("type") == "state" and m["state"] == "listening")


def audio(got):
    return [m for m in got if isinstance(m, dict) and m["type"] == "audio"]


def held(client, name):
    """``client.tts.synthesize`` or ``llm.complete_text`` waits until the test lets it go on."""
    owner = client.tts if name == "synthesize" else client.core.llm
    real, started, go = getattr(owner, name), asyncio.Event(), asyncio.Event()

    async def wait(*args, **kwargs):
        started.set()
        await go.wait()
        return await real(*args, **kwargs)

    setattr(owner, name, wait)
    return started, go


def test_one_translation_plays_after_the_other(voice_client):
    client = voice_client()
    interpreted(client, [("One.", "en"), ("Two.", "en"), ("Three.", "en")], ["Uno.", "Dos.", "Tres."])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        ws.send_json({"type": "translate", "languages": ["en", "es"]})
        collect_until(ws, lambda m: m.get("type") == "translating")
        at = []
        for _ in range(2):
            speak(ws)
            at += audio(until_listening(ws))
        assert [m["sentence_index"] for m in at] == [0, 1]  # index 0 would stop the one that still plays
        ws.send_json({"type": "interrupt"})
        speak(ws)
        assert [m["sentence_index"] for m in audio(collect_until(ws, lambda m: m.get("type") == "audio_end"))] == [0]


def test_stopping_drops_what_is_being_spoken_and_what_waits(voice_client):
    client = voice_client()
    said = [("One.", "en"), ("Two.", "en"), ("Three.", "en")]
    interpreted(client, said, ["Uno.", "Tres."])
    started, go = held(client, "synthesize")
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        ws.send_json({"type": "translate", "languages": ["en", "es"]})
        speak(ws)
        client.portal.call(started.wait)
        speak(ws)  # waits for the first one
        ws.send_json({"type": "ping"})
        collect_until(ws, lambda m: m.get("type") == "pong")
        ws.send_json({"type": "translate", "off": True})
        off = collect_until(ws, lambda m: m.get("type") == "translating" and not m["on"])
        ws.send_json({"type": "translate", "languages": ["es", "en"]})
        client.portal.call(go.set)
        again = collect_until(ws, lambda m: m.get("type") == "translating" and m["on"])
        assert not audio(off + again)
        assert said == [("Two.", "en"), ("Three.", "en")]  # the second was never listened to
        said.pop(0)
        speak(ws)
        assert line(ws)[0]["translation"] == "Tres."


def test_an_interruption_while_it_translates_counts(voice_client):
    client = voice_client()
    interpreted(client, [("One.", "en"), ("Two.", "en")], ["Uno.", "Dos."])
    started, go = held(client, "complete_text")
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        ws.send_json({"type": "translate", "languages": ["en", "es"]})
        speak(ws)
        client.portal.call(started.wait)
        ws.send_json({"type": "interrupt"})
        ws.send_json({"type": "ping"})
        collect_until(ws, lambda m: m.get("type") == "pong")
        client.portal.call(go.set)
        got = collect_until(ws, lambda m: m.get("type") == "translation")
        assert got[-1]["translation"] == "Uno." and not audio(got)
        speak(ws)
        got = collect_until(ws, lambda m: m.get("type") == "audio_end")
        assert [m["text"] for m in audio(got)] == ["Dos."]


def test_starting_ends_what_the_assistant_was_saying(voice_client):
    client = voice_client(llm=SlowProvider(replies=["A long answer about the weather. " * 20]))
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        ws.send_json({"type": "text", "text": "How is the weather?"})
        collect_until(ws, lambda m: m.get("type") == "audio")
        ws.send_json({"type": "translate", "languages": ["en", "es"]})
        collect_until(ws, lambda m: m.get("type") == "translating")
        ws.send_json({"type": "ping"})
        assert not audio(collect_until(ws, lambda m: m.get("type") == "pong"))
        session = next(iter(client.core.voice.sessions))
        assert session._turn is None or session._turn.done()


@pytest.mark.parametrize("translating", [True, False])
def test_a_stop_never_parts_a_header_from_its_sound(voice_client, translating):
    """The desktop pairs each frame with the oldest header it has, so a header alone would shift every later one."""
    client = voice_client(replies=["The weather is fine."])
    interpreted(client, [("One.", "en")], ["Uno."])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        begin(ws)
        session = next(iter(client.core.voice.sessions))
        send, reached, go = session._send_bytes, asyncio.Event(), asyncio.Event()

        async def slow(frame):
            reached.set()
            await go.wait()
            await send(frame)

        session._send_bytes = slow
        if translating:
            ws.send_json({"type": "translate", "languages": ["en", "es"]})
            speak(ws)
        else:
            ws.send_json({"type": "text", "text": "How is the weather?"})
        client.portal.call(reached.wait)
        ws.send_json({"type": "translate", "off": True} if translating else {"type": "interrupt"})
        client.portal.call(asyncio.sleep, 0.2)
        client.portal.call(go.set)
        got = collect_until(ws, lambda m: m.get("type") == "audio_end")
        at = next(n for n, m in enumerate(got) if isinstance(m, dict) and m["type"] == "audio")
        assert isinstance(got[at + 1], bytes) and got[-1]["interrupted"]


async def test_a_stop_while_sending_never_keeps_the_others_waiting(config, isolated_home):
    """Shutdown cancels also what hasn't begun yet, and what was stopped while it waited isn't sent afterwards."""
    core = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "voice.db", enable_background=False)
    sent = []

    async def send(x):
        sent.append(x)

    session = VoiceSession(core.voice, send, send)
    task = asyncio.ensure_future(session._send_frames({"n": 1}, [b"one"]))
    await asyncio.sleep(0)  # it made the inner one, which hasn't run
    for inner in list(session._side):
        inner.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert sent == [] and not session._send_lock.locked()

    async with session._send_lock:
        waiting = asyncio.ensure_future(session._send_frames({"n": 2}, [b"two"]))
        await asyncio.sleep(0.01)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
    await asyncio.wait_for(session._send_frames({"n": 3}, [b"three"]), 2)
    assert sent == [{"n": 3}, b"three"]

    await session._send_lock.acquire()
    late = asyncio.ensure_future(session._send_frames({"n": 4}, [b"four"]))
    await asyncio.sleep(0.01)
    session._send_lock.release()  # its turn comes, and only then is it stopped
    late.cancel()
    await asyncio.gather(late, return_exceptions=True)
    await asyncio.sleep(0.01)
    assert sent == [{"n": 3}, b"three"]


async def test_only_a_model_on_this_computer_is_loaded_early():
    llm = FakeProvider()
    for model, calls in (("anthropic/claude-haiku", 0), ("ollama_chat/qwen3:8b", 1)):
        llm.model_for = lambda role, model=model: model
        await interpreter.warm(llm, ES)
        assert len(llm.text_calls) == calls
