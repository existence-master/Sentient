"""The voice service in the installed app (#605): the pack's program listens and speaks, and nothing else ever does."""

import asyncio
import dataclasses
import sys

import httpx
import pytest
from fastapi.testclient import TestClient

from sentient.app import SentientApp
from sentient.gateway.app import create_app
from sentient.speech import models, pack
from sentient.speech.pack import SpeechPack
from sentient.speech.process import SpeechProgram
from sentient.voice.audio import pcm16_to_wav
from sentient.voice.base import LocalSpeechMissing, VoiceError
from sentient.voice.program import ProgramKokoro, ProgramSTT
from sentient.voice.session import VoiceSession
from sentient.voice.stt import FasterWhisperSTT
from sentient.voice.tts import SystemTTS
from tests.conftest import FakeProvider
from tests.speech.conftest import Release, good_entries, info_for, make_zip

PCM = b"\x01\x02" * 8000
WAV = pcm16_to_wav(PCM, 16000)


@pytest.fixture
def installed(config, isolated_home, router, fake_argv, monkeypatch):
    """The app as installed: with ``ready`` the pack is already there."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    def make(*, ready: bool = True, data: bytes | None = None) -> SentientApp:
        data = data or make_zip(good_entries())
        info = info_for(data)
        core = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "s.db", enable_background=False)
        voice = core.voice
        core.release = Release(router, info, data)
        voice.use_pack(SpeechPack(info))
        real = voice.pack.argv
        voice.program = SpeechProgram(lambda: real() and fake_argv())  # the real check, then the stand-in
        voice.pack.before_remove = voice.program.stop
        if ready:
            folder = voice.pack.folder
            for name, content in good_entries().items():
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(content)
            (folder / pack.MARKER).write_text(f'{{"sha256": "{info.sha256}"}}', encoding="utf-8")
        return core

    return make


async def test_it_listens_with_the_pack_also_with_local_only(installed, fake_argv):
    core = installed()
    core.config.models.local_only = True
    core.config.voice.stt_provider = "openai"  # ignored: Local only is on
    voice = core.voice
    try:
        assert isinstance(voice.stt, ProgramSTT) and isinstance(voice.dictation_stt, ProgramSTT)
        assert await voice.transcribe_pcm(PCM, 16000) == "heard 16000 bytes"
        assert await voice.transcribe_pcm(PCM * 3, 48000) == "heard 16000 bytes"
        assert (await voice.dictate(WAV, "a.wav"))["raw"] == f"heard {len(WAV)} bytes"
        assert await voice.transcribe_pcm(b"\0\0" * 100, 16000) == ""  # too short to be speech
        assert voice.stt.ready and voice.wake_stt.ready  # one model for all of them
        asked = [x for x in fake_argv.lines() if x.get("op") == "hear"]
        assert asked[0]["model"] == str(voice.pack.folder / "models" / "whisper" / "base")
        assert (await voice.status())["privacy"]["audio_local"] is True
    finally:
        await voice.stop()
    assert not voice.program.running


@pytest.mark.parametrize("state", ["missing", "downloading", "broken", "crashing"])
async def test_sound_never_goes_to_a_cloud_service(installed, router, monkeypatch, state):
    """Whatever is wrong with the pack, with keys for every service present."""
    for key in ("OPENAI_API_KEY", "DEEPGRAM_API_KEY", "ELEVENLABS_API_KEY"):
        monkeypatch.setenv(key, "sk-test")
    core = installed(ready=state in ("broken", "crashing"))
    # Answers everything else. Without it respx refuses an unknown address before it notes the request, and the voice
    # service would turn that into the very error this test expects.
    router.route().mock(return_value=httpx.Response(500))
    voice = core.voice
    sound = b"CR" + PCM if state == "crashing" else PCM
    if state == "downloading":
        voice.pack._stage = "downloading"
    if state == "broken":
        voice.program = SpeechProgram(lambda: ["no-such-program"])
    for ask in (lambda: voice.transcribe_pcm(sound, 16000), lambda: voice.dictate(sound, "a.wav"),
                lambda: voice.wake_stt.transcribe(sound, 16000)):
        with pytest.raises(VoiceError):
            await ask()
    assert not router.calls
    await voice.stop()


async def test_what_is_missing_is_said_plainly(installed):
    voice = installed(ready=False).voice
    with pytest.raises(LocalSpeechMissing, match="Download it in Settings > Voice"):
        await voice.transcribe_pcm(PCM, 16000)
    with pytest.raises(VoiceError, match=r"text on this computer\. Listening on this computer needs the speech pack"):
        await voice.dictate(WAV, "a.wav")
    with pytest.raises(VoiceError, match="wake word is heard on this computer"):
        await voice.make_wake_detector().prepare()
    status = await voice.status()
    assert status["speech_pack"]["state"] == "absent" and "speech pack" in status["stt"]["error"]
    assert all("Needs the speech pack" in i["where"] and i["local"] for i in status["privacy"]["items"])


async def test_opening_voice_downloads_nothing_but_prepare_does(installed, router, monkeypatch):
    core = installed()
    voice = core.voice
    core.config.voice.stt_model = "small"
    core.config.voice.tts_provider = "kokoro"
    small = [dataclasses.replace(f, size=5, sha256="9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4")
             for f in models.whisper_files("small")]
    monkeypatch.setattr(models, "whisper_files", lambda name: small)
    router.get(url__startswith="https://huggingface.co/").mock(return_value=httpx.Response(200, content=b"model"))
    steps = [s async for s in voice.prepare("all", download=False)]
    assert [s["stage"] for s in steps].count("error") == 2 and steps[-1]["ok"] is False
    assert not router.calls
    with pytest.raises(VoiceError, match="isn't downloaded yet"):
        await voice.transcribe_pcm(PCM, 16000)
    assert isinstance(voice.tts, ProgramKokoro)
    with pytest.raises(VoiceError, match="Kokoro voice isn't downloaded yet"):
        await voice.speak("Hello")
    steps = [s async for s in voice.prepare("stt")]
    assert steps[-1]["ok"] is True, steps
    assert await voice.transcribe_pcm(PCM, 16000) == "heard 16000 bytes"
    await voice.stop()


async def test_kokoro_speaks_with_the_pack(installed):
    core = installed()
    core.config.voice.tts_provider = "kokoro"
    folder = core.voice.pack.kokoro_folder
    folder.mkdir(parents=True)
    for f in models.kokoro_files("fp32"):
        (folder / f.name).write_bytes(b"x")
    assert (await core.voice.speak("Hello."))[:4] == b"RIFF"
    await core.voice.stop()


async def test_a_model_the_pack_does_not_know(installed):
    core = installed()
    core.config.voice.stt_model = "someone/else"
    with pytest.raises(VoiceError, match="doesn't know the speech model"):
        await core.voice.transcribe_pcm(PCM, 16000)
    assert isinstance(core.voice.tts, SystemTTS)


def test_from_source_nothing_changes(config, isolated_home):
    core = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "s.db", enable_background=False)
    assert core.voice.pack is None and isinstance(core.voice.stt, FasterWhisperSTT)
    with TestClient(create_app(core)) as client:
        client.headers["Authorization"] = f"Bearer {client.app.state.token}"
        assert client.get("/api/voice/speech-pack").json() == {"state": "not_needed"}
        assert client.get("/api/voice/status").json()["speech_pack"] is None
        assert client.post("/api/voice/speech-pack/download").status_code == 409


async def test_the_routes_download_and_remove(installed):
    core = installed(ready=False)
    app = create_app(core)
    app.state.token, app.state.sentient = "t", core  # set by the lifespan, which this client doesn't run
    seen = []

    async def listen():
        async with core.bus.subscribe() as q:
            while True:
                e = await q.get()
                if e.get("type") == "voice.speech_pack":
                    seen.append(e)

    listener = asyncio.create_task(listen())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
        assert (await client.post("/api/voice/speech-pack/download")).status_code == 401
        client.headers["Authorization"] = f"Bearer {app.state.token}"
        assert (await client.post("/api/voice/speech-pack/download")).json()["state"] == "downloading"
        await asyncio.wait({core.voice.pack._job})
        assert (await client.get("/api/voice/speech-pack")).json()["state"] == "installed"
        assert await core.voice.transcribe_pcm(PCM, 16000) == "heard 16000 bytes"
        assert core.voice.program.running
        assert (await client.delete("/api/voice/speech-pack")).json()["state"] == "absent"
        assert not core.voice.program.running and not core.voice.pack.root.exists()
    await asyncio.sleep(0.05)
    listener.cancel()
    assert seen


async def test_an_open_wake_listener_starts_working_when_the_pack_arrives(installed):
    core = installed(ready=False)
    await core.start()
    sent = []

    async def send(message):
        sent.append(message)

    session = VoiceSession(core.voice, send, send)
    core.voice.sessions.add(session)
    await session.handle_json({"type": "start", "mode": "wake", "sample_rate": 16000})
    for _ in range(100):
        if session.wake.error:
            break
        await asyncio.sleep(0.02)
    assert "speech pack" in session.wake.error
    core.voice.pack.start_download()
    await core.voice.pack._job
    for _ in range(200):
        if session.wake.ready:
            break
        await asyncio.sleep(0.05)
    assert session.wake.ready and session.wake.error is None
    await core.stop()


async def test_preloading_keeps_the_program_only_while_it_is_used(installed):
    core = installed()
    voice = core.config.voice
    voice.preload_on_start = True
    assert core.voice._keep_program()
    voice.stt_provider, voice.tts_provider = "openai", "system"
    assert not core.voice._keep_program()
    core.config.models.local_only = True
    assert core.voice._keep_program()
    await core.voice.stop()
