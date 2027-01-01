"""Speech to text and the Kokoro voice in the installed app: the same providers, run by the speech program (#605).

The installer has no speech libraries, so these ask ``sentient-speech`` from the speech pack (``sentient.speech``).
Nothing here falls back to a cloud service: without the pack, or with a broken one, the caller gets a sentence that
says so. Files are downloaded only by ``prepare`` with ``download=True``, which is a button the user pressed.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

from sentient.speech import models
from sentient.speech.errors import SpeechError, SpeechRequestError
from sentient.speech.pack import SpeechPack
from sentient.speech.process import SpeechProgram
from sentient.voice.audio import float_to_pcm16, pcm16_to_float, pcm16_to_wav, resample
from sentient.voice.base import LocalSpeechMissing, STTProvider, TTSProvider, VoiceError
from sentient.voice.stt import MIN_AUDIO_S
from sentient.voice.tts import KOKORO_KNOWN_VOICES, _kokoro_voice_entry

LOAD_TIMEOUT_S = 300.0
FILE_TIMEOUT_S = 1800.0  # a long recording on a slow computer


def _mb(files: list[models.ModelFile] | tuple[models.ModelFile, ...]) -> str:
    return f"{sum(f.size for f in files) / 1e6:.0f} MB"


async def _downloads(component: str, start: Callable[[Callable[[str, int, int], None]], Awaitable[None]]) -> AsyncIterator[dict[str, Any]]:
    """Progress lines while ``start(progress)`` downloads. Closing the generator stops the download."""
    now: dict[str, Any] = {}

    def progress(name: str, done: int, total: int) -> None:
        now.update({"file": name, "progress": round(done / total, 4), "bytes": done, "total": total})

    job = asyncio.ensure_future(start(progress))
    try:
        while not job.done():
            await asyncio.wait({job}, timeout=0.3)
            if now:
                yield {"stage": "download", "component": component, **now}
        job.result()
    finally:
        job.cancel()


class ProgramSTT(STTProvider):
    name = "faster_whisper"

    def __init__(self, pack: SpeechPack, program: SpeechProgram, model: str = "base", device: str = "auto",
                 language: str | None = None):
        self.pack = pack
        self.program = program
        self.model = model or models.BUNDLED_WHISPER
        self.language = language
        self.device = "cpu"
        self.requested_device = device

    @property
    def missing(self) -> bool:
        """Nothing on this computer can listen right now (the wake word words its advice from this)."""
        return not self.pack.installed

    @property
    def ready(self) -> bool:
        name = models.whisper_name(self.model)
        return name is not None and self.program.has_loaded(str(self.pack.whisper_folder(name)))

    def _name(self) -> str:
        name = models.whisper_name(self.model)
        if name is None:
            raise VoiceError(f"The speech pack doesn't know the speech model '{self.model}'. Pick one of "
                             + ", ".join(models.whisper_names()) + " in Settings > Voice.")
        return name

    def _folder(self) -> Path:
        if not self.pack.installed:
            raise LocalSpeechMissing(self.pack.why_not())
        name = self._name()
        if not self.pack.has_whisper(name):
            raise VoiceError(f"The speech model '{name}' isn't downloaded yet ({_mb(models.whisper_files(name))}). "
                             "Press Prepare in Settings > Voice, or go back to the model 'base'.")
        return self.pack.whisper_folder(name)

    async def _call(self, op: str, params: dict[str, Any], body: bytes = b"", *, timeout: float) -> dict[str, Any]:
        folder = self._folder()
        try:
            header, _ = await self.program.call(op, {**params, "model": str(folder)}, body, timeout=timeout)
        except SpeechRequestError as exc:
            if exc.module == "av":  # PyAV could not read the container
                raise VoiceError("This audio file couldn't be read. It may be damaged.") from exc
            self.error = f"Speech recognition failed: {exc}"
            raise VoiceError(self.error) from exc
        except SpeechError as exc:
            self.error = str(exc)
            raise VoiceError(self.error) from exc
        self.error = None
        return header

    async def transcribe(self, pcm16: bytes, sample_rate: int) -> str:
        audio = pcm16_to_float(pcm16)
        if audio.size < MIN_AUDIO_S * sample_rate:
            return ""
        if sample_rate != 16000:
            pcm16 = float_to_pcm16(resample(audio, sample_rate, 16000))
        header = await self._call("hear", {"kind": "pcm", "language": self.language, "beam": 1},
                                  pcm16[: len(pcm16) - len(pcm16) % 2], timeout=LOAD_TIMEOUT_S)
        return str(header.get("text") or "")

    async def transcribe_in(self, pcm16: bytes, sample_rate: int, languages: list[str]) -> tuple[str, str | None]:
        audio = pcm16_to_float(pcm16)
        if audio.size < MIN_AUDIO_S * sample_rate:
            return "", None
        if sample_rate != 16000:
            pcm16 = float_to_pcm16(resample(audio, sample_rate, 16000))
        # a speech pack from before #187 doesn't know ``languages``: it finds out by itself and doesn't say which
        header = await self._call("hear", {"kind": "pcm", "language": None, "languages": languages, "beam": 1},
                                  pcm16[: len(pcm16) - len(pcm16) % 2], timeout=LOAD_TIMEOUT_S)
        return str(header.get("text") or ""), header.get("language")

    async def transcribe_file(self, path: str | Path) -> str:
        self._folder()  # say what is missing before reading the file
        data = await asyncio.to_thread(Path(path).read_bytes)
        header = await self._call("hear", {"kind": "file", "language": self.language, "beam": 5}, data,
                                  timeout=FILE_TIMEOUT_S)
        return str(header.get("text") or "")

    async def prepare(self, download: bool = True) -> AsyncIterator[dict[str, Any]]:
        try:
            if not self.ready:
                if not self.pack.installed:
                    raise LocalSpeechMissing(self.pack.why_not())
                name = self._name()
                if download and not self.pack.has_whisper(name):
                    folder, wanted = self.pack.whisper_folder(name), models.whisper_files(name)
                    async for step in _downloads("stt", lambda tell: self.pack.get_models(wanted, folder, tell)):
                        yield {**step, "model": name}
                yield {"stage": "loading", "component": "stt", "model": name, "progress": None}
                await self._call("hear.load", {}, timeout=LOAD_TIMEOUT_S)
        except (VoiceError, SpeechError) as exc:
            yield {"stage": "error", "component": "stt", "message": str(exc)}
            return
        yield {"stage": "ready", "component": "stt", "progress": 1.0, "device": self.device}

    def status(self) -> dict[str, Any]:
        out = super().status()
        out["compute_type"] = "int8"
        if self.requested_device == "cuda":
            out["note"] = "The speech pack uses the processor. It can't use a graphics card yet."
        if "error" not in out:
            try:
                self._folder()
            except VoiceError as exc:
                out["error"] = str(exc)
        return out


class ProgramKokoro(TTSProvider):
    name = "kokoro"

    def __init__(self, pack: SpeechPack, program: SpeechProgram, voice: str = "", speed: float = 1.0, variant: str = "fp32"):
        self.pack = pack
        self.program = program
        self.voice = voice
        self.speed = speed
        self.variant = variant

    @property
    def ready(self) -> bool:
        return self.program.has_loaded(str(self.pack.kokoro_folder / models.kokoro_files(self.variant)[0].name))

    @property
    def downloaded(self) -> bool:
        return self.pack.has_kokoro(self.variant)

    def _files(self) -> dict[str, str]:
        if not self.pack.installed:
            missing = self.pack.why_not() if self.pack.info is None else (
                "The Kokoro voice needs the speech pack. Download it in Settings > Voice, or pick the system voice there."
            )
            raise LocalSpeechMissing(missing)
        wanted = models.kokoro_files(self.variant)
        if not self.downloaded:
            raise VoiceError(f"The Kokoro voice isn't downloaded yet ({_mb(wanted)}). Press Prepare in Settings > Voice, "
                             "or pick the system voice there.")
        folder = self.pack.kokoro_folder
        return {"model": str(folder / wanted[0].name), "voices": str(folder / wanted[1].name)}

    async def _call(self, op: str, params: dict[str, Any], voice: str) -> tuple[dict[str, Any], bytes]:
        files = self._files()
        try:
            answer = await self.program.call(op, {**params, **files, "voice": voice}, timeout=LOAD_TIMEOUT_S)
        except SpeechError as exc:
            self.error = f"Kokoro synthesis failed: {exc}" if isinstance(exc, SpeechRequestError) else str(exc)
            raise VoiceError(self.error) from exc
        self.error = None
        return answer

    async def prepare(self, download: bool = True) -> AsyncIterator[dict[str, Any]]:
        try:
            if not self.ready:
                if download and self.pack.installed and not self.downloaded:
                    wanted, folder = models.kokoro_files(self.variant), self.pack.kokoro_folder
                    async for step in _downloads("tts", lambda tell: self.pack.get_models(wanted, folder, tell)):
                        yield step
                yield {"stage": "loading", "component": "tts", "progress": None}
                await self._call("speak.load", {}, self.voice)
        except (VoiceError, SpeechError) as exc:
            yield {"stage": "error", "component": "tts", "message": str(exc)}
            return
        yield {"stage": "ready", "component": "tts", "progress": 1.0}

    async def synthesize(self, text: str, voice: str | None = None) -> bytes:
        if not text.strip():
            raise VoiceError("nothing to say")
        header, pcm = await self._call("speak", {"text": text, "speed": float(self.speed)},
                                       voice if voice is not None else self.voice)
        return pcm16_to_wav(pcm, int(header.get("rate") or 24000))

    async def voices(self) -> list[dict[str, Any]]:
        return [_kokoro_voice_entry(v) for v in KOKORO_KNOWN_VOICES]

    async def status(self) -> dict[str, Any]:
        out = await super().status()
        out.update({"downloaded": self.downloaded, "variant": self.variant})
        if "error" not in out:
            try:
                self._files()
            except VoiceError as exc:
                out["error"] = str(exc)
        return out
