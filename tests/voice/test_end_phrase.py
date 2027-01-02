"""Tests for spoken end phrases that end a voice conversation (#677)."""

from __future__ import annotations

import asyncio

import pytest

from sentient.voice.base import VoiceError
from sentient.voice.farewell import END_PHRASES, match_end_phrase
from sentient.voice.tts import KOKORO_LANG_NAME
from tests.voice.conftest import (
    SR,
    FakeWakeDetector,
    collect_until,
    frames,
    recv,
    silence,
    tone,
    types,
)


def _start(ws, **extra):
    ws.send_json({"type": "start", "sample_rate": SR, **extra})
    ready = recv(ws)
    assert ready["type"] == "ready"
    state = recv(ws)
    assert state["type"] == "state"
    return ready


def _speak(ws, ms: int = 700, tail_ms: int = 1000):
    for f in frames(silence(200) + tone(ms) + silence(tail_ms)):
        ws.send_bytes(f)


def _receive_close(ws, limit: int = 20) -> dict:
    for _ in range(limit):
        msg = ws.receive()
        if msg["type"] == "websocket.close":
            return msg
    raise AssertionError("websocket did not close")


# ----------------------------------------------------------------------------- unit tests: matching
def test_covers_every_kokoro_language():
    kokoro_bases = {code.split("-")[0] for code in KOKORO_LANG_NAME.values()}
    assert kokoro_bases <= set(END_PHRASES)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("that's all", "that's all"),
        ("That's all.", "that's all"),
        ("That’s all!", "that's all"),  # noqa: RUF001
        ("thats all", "that's all"),
        ("That's all, thanks.", "that's all"),
        ("Ok, that's all, thank you!", "that's all"),
        ("Thanks, that's all.", "that's all"),
        ("That is all.", "that is all"),
        ("That's all for now.", "that's all for now"),
        ("goodbye", "goodbye"),
        ("Goodbye!", "goodbye"),
        ("Good bye.", "good bye"),
        ("Bye", "bye"),
        ("Bye-bye!", "bye bye"),
        ("Bye for now.", "bye for now"),
        ("Okay, goodbye, thanks.", "goodbye"),
        ("Goodbye, Sentient.", "goodbye"),
        ("stop listening", "stop listening"),
        ("Stop listening.", "stop listening"),
        ("Please stop listening.", "stop listening"),
        ("Stop listening, please.", "stop listening"),
        ("we're done", "we're done"),
        ("We're done!", "we're done"),
        ("were done", "we're done"),
        ("We are done.", "we are done"),
        ("Alright, we're done, thanks.", "we're done"),
        ("End conversation.", "end conversation"),
        ("See you later.", "see you later"),
        ("Talk to you later!", "talk to you later"),
    ],
)
def test_english_end_phrases_match(text, expected):
    hit = match_end_phrase(text, "en-US", names=["Sentient"])
    assert hit is not None
    assert hit.language == "en"
    assert hit.phrase == expected
    assert hit.reply == "Goodbye."


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "...",
        "ok",
        "okay",
        "thanks",
        "thank you",
        "alright, thanks",
        "Say goodbye to Priya for me.",
        "Tell Priya goodbye.",
        "How do you say goodbye in Japanese?",
        "Stop listening to that playlist.",
        "Stop listening to the radio.",
        "Ok, stop listening to that playlist, thanks.",
        "Wait, stop listening to me for a second.",
        "That's all I need to know about Paris.",
        "That's all the ingredients.",
        "When we're done, remind me to call Mom.",
        "Tell me when we're done.",
        "I'm done with that report.",
        "Ask Sentient to say goodbye.",
        "ok, stop listening, wait no",
        "nothing else",
        "that's it",
        "no",
        "stop",
    ],
)
def test_non_ending_english_sentences_do_not_match(text):
    assert match_end_phrase(text, "en-US", names=["Sentient"]) is None


@pytest.mark.parametrize(
    ("lang", "text", "reply"),
    [
        ("es", "Adiós.", "Hasta luego."),
        ("es-MX", "Eso es todo, gracias.", "Hasta luego."),
        ("es", "Deja de escuchar, por favor.", "Hasta luego."),
        ("fr-FR", "Au revoir.", "Au revoir."),
        ("fr", "C'est tout, merci.", "Au revoir."),
        ("fr", "Arrête d'écouter.", "Au revoir."),
        ("hi-IN", "अलविदा।", "अलविदा।"),
        ("hi", "बस इतना ही, धन्यवाद।", "अलविदा।"),
        ("it", "Arrivederci.", "Arrivederci."),
        ("it-IT", "È tutto, grazie.", "Arrivederci."),
        ("it", "Smetti di ascoltare.", "Arrivederci."),
        ("pt-BR", "Tchau.", "Até logo."),
        ("pt", "Até logo, obrigado.", "Até logo."),
        ("pt", "Pare de ouvir.", "Até logo."),
        ("ja", "さようなら。", "またね。"),
        ("ja", "バイバイ！", "またね。"),  # noqa: RUF001
        ("ja", "以上です。ありがとう。", "またね。"),
        ("zh", "再见。", "再见。"),
        ("zh", "拜拜！", "再见。"),  # noqa: RUF001
        ("zh", "谢谢，就这样吧。", "再见。"),  # noqa: RUF001
    ],
)
def test_multilingual_end_phrases_match(lang, text, reply):
    hit = match_end_phrase(text, lang)
    assert hit is not None
    assert hit.language == lang.split("-")[0]
    assert hit.reply == reply


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("es", "Di adiós a Ana."),
        ("es", "gracias"),
        ("fr", "Dis au revoir à Paul."),
        ("fr", "salut"),
        ("hi", "प्रिया को अलविदा कहो।"),
        ("hi", "नमस्ते"),
        ("it", "Di arrivederci a Marco."),
        ("it", "ciao"),
        ("pt", "Diga tchau para Ana."),
        ("ja", "プリヤにさようならと言って。"),
        ("zh", "帮我对小明说再见。"),
        ("zh", "好吃"),
    ],
)
def test_multilingual_non_ending_and_ambiguous_greetings_do_not_match(lang, text):
    assert match_end_phrase(text, lang) is None


def test_auto_language_matches_any_configured_language():
    assert match_end_phrase("au revoir", "auto") is not None
    assert match_end_phrase("さようなら。", "") is not None
    assert match_end_phrase("goodbye", "es-ES") is not None
    assert match_end_phrase("goodbye", "de-DE") is not None
    assert match_end_phrase("au revoir", "en-US") is None


# ----------------------------------------------------------------------------- websocket tests
def test_end_phrase_speaks_goodbye_and_closes_socket(voice_client):
    client = voice_client(stt_texts=["That's all, thanks."])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        ready = _start(ws)
        _speak(ws)
        items = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        closed = _receive_close(ws)

    msgs = [m for m in items if isinstance(m, dict)]
    assert client.core.llm.calls == []
    assert any(m["type"] == "transcript" and m["text"] == "That's all, thanks." for m in msgs)
    assert client.tts.texts == ["Goodbye."]
    audio_idx = next(i for i, m in enumerate(items) if isinstance(m, dict) and m["type"] == "audio")
    assert items[audio_idx]["format"] == "wav"
    assert isinstance(items[audio_idx + 1], bytes) and items[audio_idx + 1][:4] == b"RIFF"
    done = next(m for m in msgs if m["type"] == "done")
    assert done["content"] == "Goodbye."
    audio_end = next(m for m in msgs if m["type"] == "audio_end")
    assert audio_end["sentences"] == 1
    ended = next(m for m in msgs if m["type"] == "ended")
    assert ended == {
        "type": "ended",
        "reason": "end_phrase",
        "phrase": "that's all",
        "mode": "conversation",
        "session_id": ready["session_id"],
    }
    assert closed == {"type": "websocket.close", "code": 1000, "reason": "end_phrase"}
    assert client.core.voice.sessions == set()


def test_sentence_containing_end_phrase_calls_model(voice_client):
    client = voice_client(stt_texts=["Say goodbye to Priya for me."], replies=["Sure, I can draft that."])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        _speak(ws)
        items = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "listening")

    assert "ended" not in types(items)
    assert len(client.core.llm.calls) == 1
    assert client.tts.texts == ["Sure, I can draft that."]


def test_end_phrase_in_wake_mode_returns_to_standby(voice_client):
    wake = FakeWakeDetector()
    client = voice_client(stt_texts=["We're done."], wake=lambda: wake)
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        ready = _start(ws, mode="wake")
        ws.send_json({"type": "wake"})
        collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "listening")
        _speak(ws)
        items = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "standby")
        ws.send_json({"type": "ping"})
        pong = collect_until(ws, lambda m: m["type"] == "pong")

    msgs = [m for m in items if isinstance(m, dict)]
    assert client.core.llm.calls == []
    assert client.tts.texts == ["Goodbye."]
    ended = next(m for m in msgs if m["type"] == "ended")
    assert ended == {
        "type": "ended",
        "reason": "end_phrase",
        "phrase": "we're done",
        "mode": "wake",
        "session_id": ready["session_id"],
    }
    assert wake.resets >= 1
    assert pong[-1] == {"type": "pong"}


def test_text_message_end_phrase_works_without_stt(voice_client):
    client = voice_client()
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        ready = _start(ws)
        ws.send_json({"type": "text", "text": "Stop listening."})
        items = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        closed = _receive_close(ws)

    msgs = [m for m in items if isinstance(m, dict)]
    assert client.stt.calls == []
    assert client.core.llm.calls == []
    assert client.tts.texts == ["Goodbye."]
    ended = next(m for m in msgs if m["type"] == "ended")
    assert ended["phrase"] == "stop listening" and ended["session_id"] == ready["session_id"]
    assert closed["reason"] == "end_phrase"


def test_end_phrase_works_for_glasses_pcm16(voice_client):
    client = voice_client(stt_texts=["Goodbye."])
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws, channel="glasses", audio_format="pcm16", output_sample_rate=16000)
        _speak(ws)
        items = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        closed = _receive_close(ws)

    audio_idx = next(i for i, m in enumerate(items) if isinstance(m, dict) and m["type"] == "audio")
    assert items[audio_idx]["format"] == "pcm16"
    assert isinstance(items[audio_idx + 1], bytes)
    assert any(isinstance(m, dict) and m["type"] == "ended" and m["phrase"] == "goodbye" for m in items)
    assert closed["reason"] == "end_phrase"


def test_end_phrase_still_ends_when_tts_fails(voice_client):
    client = voice_client(stt_texts=["goodbye"])

    async def boom(text, voice=None):
        raise VoiceError("tts offline")

    client.tts.synthesize = boom
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        _speak(ws)
        items = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        closed = _receive_close(ws)

    msgs = [m for m in items if isinstance(m, dict)]
    assert any(m["type"] == "error" and "tts offline" in m["message"] for m in msgs)
    assert next(m for m in msgs if m["type"] == "audio_end")["sentences"] == 0
    assert next(m for m in msgs if m["type"] == "ended")["reason"] == "end_phrase"
    assert closed["reason"] == "end_phrase"


def test_end_phrase_uses_configured_language_reply(voice_client):
    client = voice_client(stt_texts=["Eso es todo, gracias."])
    client.core.config.assistant.language = "es-ES"
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        _speak(ws)
        items = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        _receive_close(ws)

    msgs = [m for m in items if isinstance(m, dict)]
    assert client.core.llm.calls == []
    assert client.tts.texts == ["Hasta luego."]
    assert next(m for m in msgs if m["type"] == "ended")["phrase"] == "eso es todo"


def test_end_phrase_interrupt_suppresses_goodbye_audio_and_duplicate_audio_end(voice_client):
    client = voice_client()
    loop_holder: list[asyncio.AbstractEventLoop] = []
    release_holder: list[asyncio.Event] = []
    orig_synth = client.tts.synthesize

    async def slow_synth(text, voice=None):
        ev = asyncio.Event()
        loop_holder.append(asyncio.get_running_loop())
        release_holder.append(ev)
        await ev.wait()
        return await orig_synth(text, voice)

    client.tts.synthesize = slow_synth
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        ws.send_json({"type": "text", "text": "Goodbye."})
        transcript = collect_until(ws, lambda m: m["type"] == "transcript")
        assert transcript[-1]["text"] == "Goodbye."
        # Interrupt while farewell synthesis is still in flight; then let synthesis return.
        ws.send_json({"type": "interrupt"})
        interrupted = collect_until(ws, lambda m: m["type"] == "audio_end")
        assert interrupted[-1]["interrupted"] is True
        assert loop_holder and release_holder
        loop_holder[0].call_soon_threadsafe(release_holder[0].set)
        rest = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        closed = _receive_close(ws)

    all_items = [*interrupted, *rest]
    msgs = [m for m in all_items if isinstance(m, dict)]
    assert not any(m["type"] == "audio" for m in msgs)
    assert not any(isinstance(m, bytes) for m in all_items)
    audio_ends = [m for m in msgs if m["type"] == "audio_end"]
    assert len(audio_ends) == 1
    assert audio_ends[0]["interrupted"] is True
    assert next(m for m in msgs if m["type"] == "done")["content"] == "Goodbye."
    assert next(m for m in msgs if m["type"] == "ended")["reason"] == "end_phrase"
    assert closed["reason"] == "end_phrase"
    assert client.core.voice.sessions == set()

@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("I'm done.", "en"),
        ("I am done", "en"),
        ("Ok, I'm done!", "en"),
        ("ya terminé", "es"),
        ("ya termine", "es"),
        ("j'ai fini", "fr"),
        ("ho finito", "it"),
        ("terminei", "pt"),
        ("हो गया", "hi"),
    ],
)
def test_first_person_done_phrases_do_not_end(text: str, language: str) -> None:
    assert match_end_phrase(text, lang=language) is None


def test_end_phrase_uses_matching_voice_and_skips_audio_when_missing(voice_client):
    client = voice_client(stt_texts=["さようなら。"])
    client.core.config.assistant.language = "ja"
    seen: list[str] = []

    async def fake_voice_for(code: str):
        seen.append(code)
        return "ja-voice"

    client.core.voice.voice_for = fake_voice_for
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws)
        _speak(ws)
        items = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        _receive_close(ws)

    msgs = [m for m in items if isinstance(m, dict)]
    assert seen == ["ja"]
    assert client.tts.voices_used == ["ja-voice"]
    assert next(m for m in msgs if m["type"] == "audio")["language"] == "ja"
    assert next(m for m in msgs if m["type"] == "ended")["reason"] == "end_phrase"

    client2 = voice_client(stt_texts=["さようなら。"])
    client2.core.config.assistant.language = "ja"

    async def no_voice(code: str):
        return None

    client2.core.voice.voice_for = no_voice
    with client2.websocket_connect(f"/ws/voice?token={client2.token}") as ws:
        _start(ws)
        _speak(ws)
        items2 = collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "idle")
        _receive_close(ws)

    msgs2 = [m for m in items2 if isinstance(m, dict)]
    assert client2.tts.texts == []
    assert not any(m["type"] == "audio" for m in msgs2)
    assert next(m for m in msgs2 if m["type"] == "text_delta")["text"] == "またね。"
    assert next(m for m in msgs2 if m["type"] == "done")["content"] == "またね。"
    assert next(m for m in msgs2 if m["type"] == "audio_end")["sentences"] == 0
    assert next(m for m in msgs2 if m["type"] == "ended")["reason"] == "end_phrase"


def test_end_phrase_wake_mode_clears_pending_judgement_before_standby(voice_client):
    from sentient.voice.session import _Judging

    client = voice_client(wake=lambda: FakeWakeDetector())
    with client.websocket_connect(f"/ws/voice?token={client.token}") as ws:
        _start(ws, mode="wake")
        ws.send_json({"type": "wake"})
        collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "listening")

        # Grab the live VoiceSession and simulate a pending judgement active when goodbye finishes.
        session = next(iter(client.core.voice.sessions))
        seen_at_standby: dict[str, object] = {}
        orig_set_state = session.set_state

        async def spy_set_state(state: str):
            if state == "speaking":
                pending_req = session._next_request()
                seen_at_standby["pending_req"] = pending_req
                session._judging = _Judging(None, pending_req, b"\x00\x00", 0.0, False)  # type: ignore[arg-type]
            elif state == "standby":
                seen_at_standby["current"] = session._current
                seen_at_standby["judging"] = session._judging
            return await orig_set_state(state)

        session.set_state = spy_set_state

        ws.send_json({"type": "text", "text": "Goodbye."})
        collect_until(ws, lambda m: m["type"] == "state" and m["state"] == "standby")

    assert "pending_req" in seen_at_standby
    assert seen_at_standby["current"] > seen_at_standby["pending_req"]  # type: ignore[operator]
    assert seen_at_standby["judging"] is None

