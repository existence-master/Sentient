"""Voice service: STT/TTS providers plus the live voice conversations.

Providers are built lazily from ``config.voice`` on first use and rebuilt when
the relevant settings change (``config.updated`` on the bus, or detected on the
next access). Nothing heavy loads at app start unless ``voice.preload_on_start``
is on: faster-whisper and Kokoro load on the first transcription / synthesis,
when a voice session opens (background warm-up), or when the UI calls ``prepare``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys
import tempfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from sentient.services import Service, cancel_tasks
from sentient.speech.pack import SpeechPack, shipped_pack
from sentient.speech.process import SpeechProgram
from sentient.voice import interpreter
from sentient.voice.audio import MAX_AUDIO_BYTES, audio_suffix
from sentient.voice.base import (
    LocalSpeechMissing,
    STTProvider,
    TTSProvider,
    VoiceError,
)
from sentient.voice.dictation import Cleanup, clean_dictation
from sentient.voice.interpreter import Pair
from sentient.voice.program import ProgramKokoro, ProgramSTT
from sentient.voice.session import Abort, SendBytes, SendJSON, VoiceSession
from sentient.voice.stt import FasterWhisperSTT, build_stt, stt_language
from sentient.voice.text import clean_for_speech, is_speakable
from sentient.voice.tts import KokoroTTS, build_tts
from sentient.voice.vad import EnergyVAD
from sentient.voice.wake import OpenWakeWordDetector, WakeDetector, WhisperWakeDetector

if TYPE_CHECKING:  # pragma: no cover
    from sentient.config.schema import VoiceConfig

log = logging.getLogger(__name__)


class DictationStopped(VoiceError):
    """Stop everything cancelled a dictation that was still being transcribed or cleaned up."""


class VoiceService(Service):
    name = "voice"

    def __init__(self, app):
        super().__init__(app)
        self._stt: STTProvider | None = None
        self._tts: TTSProvider | None = None
        self._stt_sig: tuple | None = None
        self._tts_sig: tuple | None = None
        self._stt_override: STTProvider | None = None
        self._tts_override: TTSProvider | None = None
        self._wake_stt: STTProvider | None = None
        self._wake_stt_sig: tuple | None = None
        self._dictation_stt: STTProvider | None = None
        self._dictation_stt_sig: tuple | None = None
        self._dictations: set[asyncio.Task] = set()
        self._wake_factory: Callable[[], WakeDetector] | None = None
        self._warm_task: asyncio.Task | None = None
        self._warmed: tuple[int, int] | None = None
        self.sessions: set[VoiceSession] = set()
        self._tasks: set[asyncio.Task] = set()
        # The installed app has no speech libraries of its own: it uses the speech pack's program (#605).
        # From source both are None and the libraries run in this process.
        self.pack: SpeechPack | None = None
        self.program: SpeechProgram | None = None
        if getattr(sys, "frozen", False):
            self.use_pack(SpeechPack(shipped_pack()))

    def use_pack(self, pack: SpeechPack) -> None:
        """Listen and speak with ``pack`` instead of libraries in this process."""
        self.pack = pack
        self.program = SpeechProgram(pack.argv, stay=self._keep_program)
        pack.on_change = self._pack_changed
        pack.before_remove = self.program.stop

    def _keep_program(self) -> bool:
        """Preloading keeps the models in memory, but only while the settings use one of them."""
        v = self.config
        return v.preload_on_start and (
            v.stt_provider == "faster_whisper" or self.app.config.models.local_only or v.tts_provider == "kokoro")

    def _pack_changed(self, status: dict[str, Any]) -> None:
        self.app.bus.publish("voice.speech_pack", status)
        if status["state"] == "installed":
            for session in list(self.sessions):
                session.retry_wake()  # it gave up on the wake word when there was no pack

    def _local_stt(self, model: str, device: str, language: str | None) -> STTProvider:
        """The recogniser that runs on this computer. Never anything else, whatever is missing."""
        if self.pack is not None and self.program is not None:
            return ProgramSTT(self.pack, self.program, model, device, language)
        return FasterWhisperSTT(model, device, language)

    def _kokoro(self, voice: str, speed: float, variant: str) -> TTSProvider:
        if self.pack is not None and self.program is not None:
            return ProgramKokoro(self.pack, self.program, voice, speed, variant)
        return KokoroTTS(voice, speed, variant)

    # ------------------------------------------------------------------ config / providers
    @property
    def config(self) -> VoiceConfig:
        return self.app.config.voice

    def use_providers(self, *, stt: STTProvider | None = None, tts: TTSProvider | None = None) -> None:
        """Inject providers (tests, embedders). They win over config until cleared with None."""
        self._stt_override = stt
        self._tts_override = tts

    def use_wake_detector(self, factory: Callable[[], WakeDetector] | None) -> None:
        """Inject a wake detector factory (one detector per session). None restores the configured engine."""
        self._wake_factory = factory

    def _stt_signature(self) -> tuple:
        cfg = self.app.config
        v = cfg.voice
        openai = cfg.models.providers.get("openai")
        return (v.stt_provider, v.stt_model, v.stt_device, v.stt_language or cfg.assistant.language,
                openai.api_base if openai else None, cfg.models.local_only)

    def _tts_signature(self) -> tuple:
        cfg = self.app.config
        v = cfg.voice
        openai = cfg.models.providers.get("openai")
        return (v.tts_provider, v.tts_model, v.kokoro_variant, openai.api_base if openai else None,
                cfg.models.local_only)

    def _wake_stt_signature(self) -> tuple:
        cfg = self.app.config
        return (cfg.voice.wake_whisper_model, cfg.voice.stt_language or cfg.assistant.language)

    @property
    def stt(self) -> STTProvider:
        if self._stt_override is not None:
            return self._stt_override
        sig = self._stt_signature()
        if self._stt is None or sig != self._stt_sig:
            if self._stt is not None:
                self._stt.close()
            self._stt, self._stt_sig = build_stt(self.app.config, self._local_stt), sig
        return self._stt

    @property
    def tts(self) -> TTSProvider:
        if self._tts_override is not None:
            return self._tts_override
        sig = self._tts_signature()
        if self._tts is None or sig != self._tts_sig:
            if self._tts is not None:
                self._tts.close()
            self._tts, self._tts_sig = build_tts(self.app.config, self._kokoro), sig
        # voice and speed are cheap to change in place (no model reload)
        self._tts.voice = self.config.tts_voice
        self._tts.speed = self.config.tts_speed
        return self._tts

    @property
    def wake_stt(self) -> STTProvider:
        """The small local whisper model the ``whisper`` wake engine listens with (always on the CPU,
        never a cloud STT: ambient speech does not leave the machine)."""
        v = self.config
        if (
            self._stt_override is None
            and v.stt_provider == "faster_whisper"
            and v.stt_model == v.wake_whisper_model
            and v.stt_device in ("auto", "cpu")
        ):
            return self.stt  # same model already used for utterances: load it once
        sig = self._wake_stt_signature()
        if self._wake_stt is None or sig != self._wake_stt_sig:
            if self._wake_stt is not None:
                self._wake_stt.close()
            language = stt_language(v.stt_language or self.app.config.assistant.language)
            self._wake_stt, self._wake_stt_sig = self._local_stt(v.wake_whisper_model, "cpu", language), sig
        return self._wake_stt

    def _dictation_language(self) -> str | None:
        cfg = self.app.config
        return stt_language(cfg.voice.dictation.language or cfg.voice.stt_language or cfg.assistant.language)

    def _dictation_stt_signature(self) -> tuple:
        v = self.config
        model = v.stt_model if v.stt_provider == "faster_whisper" else "base"
        return (model, v.stt_device, self._dictation_language())

    @property
    def dictation_stt(self) -> STTProvider:
        """Speech recognition for push to talk and dictation: always faster-whisper on this computer, so dictated
        speech never leaves the machine even when a cloud STT is chosen for voice chats."""
        if self._stt_override is not None:
            return self._stt_override
        v = self.config
        sig = self._dictation_stt_signature()
        chat_language = stt_language(v.stt_language or self.app.config.assistant.language)
        if v.stt_provider == "faster_whisper" and sig == (v.stt_model, v.stt_device, chat_language):
            if self._dictation_stt is not None:  # settings now match voice chats: free the second model
                self._dictation_stt.close()
                self._dictation_stt = self._dictation_stt_sig = None
            return self.stt  # same local model and language as voice chats: load it once
        if self._dictation_stt is None or sig != self._dictation_stt_sig:
            if self._dictation_stt is not None:
                self._dictation_stt.close()
            self._dictation_stt, self._dictation_stt_sig = self._local_stt(*sig), sig
        return self._dictation_stt

    def make_wake_detector(self) -> WakeDetector:
        if self._wake_factory is not None:
            return self._wake_factory()
        v = self.config
        if v.wake_engine == "openwakeword":
            return OpenWakeWordDetector(v.wake_word, v.wake_sensitivity, v.wake_model)
        return WhisperWakeDetector(self.wake_stt, v.wake_word, v.wake_sensitivity)

    def refresh(self) -> None:
        """Drop providers whose settings changed so their models free memory now."""
        if self._stt is not None and self._stt_signature() != self._stt_sig:
            self._stt.close()
            self._stt = self._stt_sig = None
        if self._tts is not None and self._tts_signature() != self._tts_sig:
            self._tts.close()
            self._tts = self._tts_sig = None
        if self._wake_stt is not None and self._wake_stt_signature() != self._wake_stt_sig:
            self._wake_stt.close()
            self._wake_stt = self._wake_stt_sig = None
        if self._dictation_stt is not None and self._dictation_stt_signature() != self._dictation_stt_sig:
            self._dictation_stt.close()
            self._dictation_stt = self._dictation_stt_sig = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self.pack is not None:
            await asyncio.to_thread(self.pack.clean_up)
        self._loops.append(asyncio.create_task(self._watch_config(), name="voice:config"))
        if self.config.preload_on_start and self.app.enable_background:
            self.warm(force=True)

    async def _watch_config(self) -> None:
        async with self.app.bus.subscribe() as q:
            while True:
                event = await q.get()
                if event.get("type") == "config.updated":
                    try:
                        self.refresh()
                    except Exception:
                        log.exception("voice: provider refresh failed")

    async def stop(self) -> None:
        for session in list(self.sessions):
            with contextlib.suppress(Exception):
                await session.close()
        self.sessions.clear()
        for t in list(self._tasks):
            t.cancel()
        for t in list(self._tasks):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        await super().stop()
        for provider in (self._stt, self._tts, self._wake_stt, self._dictation_stt):
            if provider is not None:
                with contextlib.suppress(Exception):
                    provider.close()
        if self.pack is not None:
            await self.pack.close()
        if self.program is not None:
            await self.program.stop()
        self._stt = self._tts = self._wake_stt = self._dictation_stt = None
        self._stt_sig = self._tts_sig = self._wake_stt_sig = self._dictation_stt_sig = None

    async def halt(self) -> int:
        """Stop everything: cancel every voice reply and dictation in progress (sessions stay open)."""
        stopped = await cancel_tasks(self._dictations)
        for session in list(self.sessions):
            with contextlib.suppress(Exception):
                stopped += int(await session.stop_turn())
        return stopped

    def track(self, task: asyncio.Task) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def warm(self, *, force: bool = False) -> None:
        """Load STT and TTS in the background so the first utterance does not pay for it.

        Called when a voice session opens (and at startup with ``preload_on_start``). Skipped for
        apps without background work (tests) unless forced; idempotent per provider pair.
        """
        if not (force or self.app.enable_background):
            return
        if self._warm_task is not None and not self._warm_task.done():
            return
        try:
            key = (id(self.stt), id(self.tts))
        except Exception as exc:
            log.debug("voice warm-up skipped: %s", exc)
            return
        if key == self._warmed and (self.program is None or self.program.running):
            return  # the speech program stops when idle, and then has to load the models again
        self._warmed = key
        self._warm_task = asyncio.get_running_loop().create_task(self._warm(), name="voice:warm")
        self.track(self._warm_task)

    async def _warm(self) -> None:
        async for step in self.prepare("all", download=False):  # nobody pressed a button
            if step.get("stage") == "error":
                log.warning("voice warm-up: %s %s", step.get("component"), step.get("message"))

    # ------------------------------------------------------------------ public API
    def wake_status(self) -> dict[str, Any]:
        v = self.config
        try:
            detector = self.make_wake_detector()
            try:
                return detector.status()
            finally:
                detector.close()
        except Exception as exc:
            return {"engine": v.wake_engine, "phrase": v.wake_word, "ready": False, "error": str(exc)}

    async def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"sessions": len(self.sessions)}
        try:
            out["stt"] = self.stt.status()
        except Exception as exc:
            out["stt"] = {"provider": self.config.stt_provider, "model": self.config.stt_model,
                          "ready": False, "device": None, "error": str(exc)}
        try:
            out["tts"] = await self.tts.status()
        except Exception as exc:
            out["tts"] = {"provider": self.config.tts_provider, "voice": self.config.tts_voice,
                          "ready": False, "voices": [], "error": str(exc)}
        out["wake"] = self.wake_status()
        out["privacy"] = self.privacy()
        out["speech_pack"] = self.pack_status()
        return out

    def pack_status(self) -> dict[str, Any] | None:
        """**SpeechPackStatus**, or None when running from source, which has no use for the pack."""
        return self.pack.status() if self.pack is not None else None

    def privacy(self) -> dict[str, Any]:
        """**VoicePrivacy**: where the sound from each microphone goes, read from the settings (#170).

        ``{audio_local, items: [{id, label, local, where}], replies: {local, where}}``. ``audio_local`` is true when
        no recording leaves this computer. Spoken replies are listed apart: what goes out for them is text."""
        cfg = self.app.config
        v = cfg.voice
        local_only = cfg.models.local_only
        here = "Turned into text on this computer. The recording never leaves it."
        if self.pack is not None and not self.pack.installed:
            here = ("Needs the speech pack before it works. Your voice is not sent anywhere." if self.pack.info
                    else "Not available in this app. Your voice is not sent anywhere.")
        chats_local, chats_where = True, here
        if v.stt_provider != "faster_whisper" and not local_only:
            service = {"openai": "OpenAI", "deepgram": "Deepgram", "elevenlabs": "ElevenLabs"}.get(v.stt_provider, v.stt_provider)
            chats_local, chats_where = False, f"Sent to {service} to be turned into text."
            if v.stt_provider == "openai":
                openai = cfg.models.providers.get("openai")
                host = (urlparse(openai.api_base).hostname or "") if openai and openai.api_base else ""
                if host in {"localhost", "127.0.0.1", "::1"}:
                    chats_local, chats_where = True, f"Turned into text by the speech service at {host} on this computer."
                elif host:
                    chats_where = f"Sent to {host} to be turned into text."
        items = [
            {"id": "dictation", "label": "Push to talk and dictation", "local": True, "where": here},
            {"id": "wake", "label": "Listening for the wake word", "local": True,
             "where": here if self.pack is not None and not self.pack.installed
             else "Checked on this computer. What you say after it is handled like a voice chat."},
            {"id": "voice", "label": "Voice chats, also from your phone and glasses", "local": chats_local,
             "where": chats_where},
            {"id": "voice_notes", "label": "Voice messages you send from a messaging app", "local": chats_local,
             "where": chats_where},
        ]  # fmt: skip
        if v.tts_provider in {"openai", "elevenlabs"} and not local_only:
            name = "OpenAI" if v.tts_provider == "openai" else "ElevenLabs"
            replies = {"local": False, "where": f"The text of each reply is sent to {name} to be read aloud."}
        else:
            replies = {"local": True, "where": "Spoken on this computer."}
        return {"audio_local": all(i["local"] for i in items), "items": items, "replies": replies}

    async def prepare(self, target: str = "all", *, download: bool = True) -> AsyncIterator[dict[str, Any]]:
        """Download and load local models, yielding progress dicts ``{stage, component, progress, ...}``. With
        ``download=False`` the installed app only loads what is already here.

        ``all`` covers STT and TTS; the wake engine is only prepared when asked for (``wake``).
        """
        ok = True
        names = {"all": ["stt", "tts"], "stt": ["stt"], "tts": ["tts"], "wake": ["wake"]}.get(target, [])
        for name in names:
            detector: WakeDetector | None = None
            try:
                if name == "wake":
                    detector = self.make_wake_detector()
                    steps = detector.prepare_steps()
                else:
                    steps = (self.stt if name == "stt" else self.tts).prepare(download)
                async for step in steps:
                    ok = ok and step.get("stage") != "error"
                    yield step
            except Exception as exc:
                ok = False
                yield {"stage": "error", "component": name, "message": str(exc)}
            finally:
                if detector is not None:
                    detector.close()
        yield {"stage": "done", "progress": 1.0, "ok": ok}

    async def transcribe_pcm(self, pcm16: bytes, sample_rate: int) -> str:
        try:
            return await self.stt.transcribe(pcm16, sample_rate)
        except VoiceError:
            raise
        except Exception as exc:
            raise VoiceError(f"transcription failed: {exc}") from exc

    async def transcribe_in(self, pcm16: bytes, sample_rate: int, pair: Pair) -> tuple[str, str]:
        """Spoken translation (#187): what was said, and in which of the two languages."""
        try:
            text, said = await self.stt.transcribe_in(pcm16, sample_rate, [pair.mine, pair.theirs])
            code = interpreter.language(said)
            if text and code not in (pair.mine, pair.theirs):
                code = await interpreter.which(self.app.llm, text, pair)
            return text, code or pair.mine
        except VoiceError:
            raise
        except Exception as exc:
            raise VoiceError(f"transcription failed: {exc}") from exc

    async def voice_for(self, code: str) -> str | None:
        """A voice that speaks the language ``code``, or None when the speech engine has none (#187)."""
        tts = self.tts
        if tts.any_language:
            return tts.voice
        try:
            voices = await tts.voices()
        except Exception as exc:
            log.debug("voice listing failed: %s", exc)
            voices = []
        chosen = [v for v in voices if v.get("id") == tts.voice]  # the user's own voice first
        found = interpreter.voice_for([*chosen, *voices], code)
        if found is None and not chosen and code == interpreter.language(self.app.config.assistant.language):
            return tts.voice  # the default one reads the replies already
        return found

    async def transcribe_file(self, path: str | Path, *, stt: STTProvider | None = None) -> str:
        try:
            return await (stt or self.stt).transcribe_file(path)
        except VoiceError:
            raise
        except Exception as exc:
            if type(exc).__module__.split(".")[0] == "av":  # PyAV could not read the container
                raise VoiceError(f"could not decode the audio file: {exc}") from exc
            raise VoiceError(f"transcription failed: {exc}") from exc

    async def transcribe_bytes(self, data: bytes, filename: str = "", *, stt: STTProvider | None = None) -> str:
        """Transcribe a complete audio file held in memory (ogg/opus voice notes, webm, m4a, mp3, wav, flac).

        The container is taken from ``filename``'s extension, or sniffed from the bytes. Raises
        ``VoiceError`` with a message that can be shown to the user.
        """
        if not data:
            raise VoiceError("the audio file is empty")
        if len(data) > MAX_AUDIO_BYTES:
            raise VoiceError("the audio file is too large (max 50 MB)")
        suffix = audio_suffix(filename, data)
        if not suffix:
            raise VoiceError("unsupported audio type; send ogg/opus, webm, m4a, mp3, wav or flac")
        fd, tmp = tempfile.mkstemp(prefix="sentient-audio-", suffix=suffix)
        os.close(fd)
        try:
            await asyncio.to_thread(Path(tmp).write_bytes, data)
            return await self.transcribe_file(tmp, stt=stt)
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp)

    async def dictate(self, data: bytes, filename: str = "", *, cleanup: Cleanup | None = None) -> dict[str, Any]:
        """Push to talk and dictation: transcribe on this computer, then clean up per ``cleanup`` (default
        ``voice.dictation.cleanup``).

        Returns ``{text, raw, cleanup, polished}``. Raises ``DictationStopped`` when Stop everything cancels it and
        ``VoiceError`` for audio or recognition problems."""
        mode: Cleanup = cleanup or self.config.dictation.cleanup
        job = asyncio.get_running_loop().create_task(self._dictate(data, filename, mode), name="voice:dictate")
        self._dictations.add(job)
        job.add_done_callback(self._dictations.discard)
        try:
            await asyncio.wait({job})
        except asyncio.CancelledError:  # the caller went away (window closed the request)
            job.cancel()
            raise
        if job.cancelled():
            raise DictationStopped("Stopped by Stop everything.")
        return job.result()

    async def _dictate(self, data: bytes, filename: str, cleanup: Cleanup) -> dict[str, Any]:
        try:
            raw = await self.transcribe_bytes(data, filename, stt=self.dictation_stt)
        except LocalSpeechMissing as exc:  # a cloud service is no answer here: dictated speech stays on the computer
            raise VoiceError(f"Dictation and push to talk turn speech into text on this computer. {exc}") from exc
        return await clean_dictation(self.app.llm, raw, cleanup)

    async def synthesize(self, sentence: str, voice: str | None = None) -> bytes:
        """Synthesize text that is already speech-clean (one sentence from the splitter)."""
        try:
            return await self.tts.synthesize(sentence, voice)
        except VoiceError:
            raise
        except Exception as exc:
            raise VoiceError(f"speech synthesis failed: {exc}") from exc

    async def speak(self, text: str, voice: str | None = None) -> bytes:
        """Markdown in, WAV out (the REST ``/api/voice/speak`` path)."""
        spoken = clean_for_speech(text)
        if not is_speakable(spoken):
            raise VoiceError("nothing to say")
        return await self.synthesize(spoken, voice or None)

    def make_vad(self, sample_rate: int) -> EnergyVAD:
        v = self.config
        return EnergyVAD(
            sample_rate,
            silence_ms=v.vad_silence_ms,
            min_speech_ms=v.vad_min_speech_ms,
            max_utterance_ms=int(v.vad_max_utterance_s * 1000),
        )

    def open_session(
        self,
        send_json: SendJSON,
        send_bytes: SendBytes,
        *,
        node: dict[str, Any] | None = None,
        abort: Abort | None = None,
    ) -> VoiceSession:
        """``abort`` closes the client's socket; the microphone indicator's Turn off uses it (#170)."""
        session = VoiceSession(self, send_json, send_bytes, node=node, abort=abort)
        self.sessions.add(session)
        return session

    async def close_session(self, session: VoiceSession, *, cancel_turn: bool = True) -> None:
        try:
            await session.close(cancel_turn=cancel_turn)
        finally:
            self.sessions.discard(session)

    def publish_state(self, session_id: str | None, state: str) -> None:
        self.app.bus.publish("voice.state", {"state": state, "session_id": session_id})

    # ------------------------------------------------------------------ spoken translation (#187)
    def publish_caption(self, session: VoiceSession, line: dict[str, Any] | None) -> None:
        """What is being translated, for the user's phone: glasses have no screen."""
        pair, node = session.interpreting, session.node or {}
        nodes = getattr(self.app, "nodes", None)
        if nodes is None or not session.session_id:
            return
        nodes.push_captions({
            "type": "captions", "id": session.session_id, "on": pair is not None,
            "device": str(node.get("name") or "This computer"),
            "languages": [pair.mine, pair.theirs] if pair else [], **({"line": line} if line else {}),
        }, skip=str(node.get("node_id") or ""))  # fmt: skip

    async def stop_interpreting(self, session_id: str) -> bool:
        """Stop a translation from another device: the phone that shows its captions."""
        for session in list(self.sessions):
            if session.session_id == session_id and await session.stop_interpreting():
                return True
        return False

    # ------------------------------------------------------------------ the microphone indicator (#170)
    def mic_purpose(self, session: VoiceSession) -> str:
        if session.state == "standby":
            phrase = " ".join(self.config.wake_word.split()).title() or "the wake word"
            return f"Listening for '{phrase}'"
        if session.interpreting is not None:
            return "Translating"
        return "Voice chat"

    def mic_on(self, session: VoiceSession) -> None:
        """A voice client's microphone is live (audio arrives), or what it is for changed."""
        node = session.node or {}
        if node.get("node_id"):
            device_id, device = str(node["node_id"]), str(node.get("name") or "Device")
            kind = str(node.get("kind") or "custom")
        else:  # the desktop app's own voice mode and wake word listener
            device_id, device, kind = "desktop", "This computer", "desktop"
        self.app.sensors.start(
            session.mic_use_id, "mic", device_id=device_id, device=device, device_kind=kind,
            purpose=self.mic_purpose(session), stop=session.stop_mic,
        )  # fmt: skip

    def mic_off(self, session: VoiceSession) -> None:
        self.app.sensors.end(session.mic_use_id)
