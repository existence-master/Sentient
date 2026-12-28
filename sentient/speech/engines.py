"""What Sentient asks of faster-whisper and Kokoro, the same from source and in the speech program."""

from __future__ import annotations

import os
from typing import Any

KOKORO_DEFAULT_VOICE = "af_heart"
# first letter of a voice id is its language
KOKORO_LANG = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "p": "pt-br", "j": "ja", "z": "cmn"}


def cpu_threads() -> int:
    return max(1, min(8, (os.cpu_count() or 4) // 2))


def warm_up_whisper(model: Any) -> None:
    """The first real transcription otherwise pays CTranslate2's one-time setup."""
    import numpy as np

    segments, _info = model.transcribe(
        np.zeros(16000, dtype=np.float32), beam_size=1, vad_filter=False, language="en"
    )
    list(segments)


def run_whisper(model: Any, audio: Any, language: str | None, beam_size: int) -> str:
    """``audio``: 16 kHz float samples, a file path or a binary file object."""
    segments, _info = model.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        vad_filter=True,
        condition_on_previous_text=False,
        without_timestamps=True,
    )
    parts = []
    for seg in segments:
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            continue  # classic whisper hallucination on noise ("Thank you.")
        parts.append(seg.text.strip())
    return " ".join(p for p in parts if p).strip()


def resolve_kokoro_voice(kokoro: Any, voice: str) -> str:
    wanted = (voice or "").strip()
    available = set(kokoro.get_voices())
    if wanted in available:
        return wanted
    return KOKORO_DEFAULT_VOICE if KOKORO_DEFAULT_VOICE in available else sorted(available)[0]


def run_kokoro(kokoro: Any, text: str, voice: str, speed: float) -> tuple[Any, int]:
    """-> (float samples, sample rate)"""
    vid = resolve_kokoro_voice(kokoro, voice)
    return kokoro.create(text, voice=vid, speed=float(speed), lang=KOKORO_LANG.get(vid[:1], "en-us"))


def warm_up_kokoro(kokoro: Any, voice: str) -> None:
    """onnxruntime's first run is slow; pay it while loading, not on the first reply."""
    kokoro.create("Hi.", voice=resolve_kokoro_voice(kokoro, voice), speed=1.0, lang="en-us")
