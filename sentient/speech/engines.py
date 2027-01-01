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


def read_audio(source: Any) -> Any:
    """Any sound file (a path or a binary file object) as 16 kHz mono float samples.

    faster-whisper 1.2.1 does this too, but passes PyAV an option that PyAV 19 no longer has.
    """
    import av
    import numpy as np

    samples = []
    with av.open(source, mode="r") as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        frames = container.decode(audio=0)
        while True:
            try:
                frame = next(frames, None)
            except av.error.InvalidDataError:
                continue  # a damaged piece: keep what can be read
            samples += [part.to_ndarray().reshape(-1) for part in resampler.resample(frame)]
            if frame is None:  # that was the rest of the resampler's buffer
                break
    return np.concatenate(samples).astype(np.float32) / 32768 if samples else np.zeros(0, dtype=np.float32)


def run_whisper(model: Any, audio: Any, language: str | None, beam_size: int) -> str:
    """``audio``: 16 kHz float samples, a file path or a binary file object."""
    if isinstance(audio, (str, os.PathLike)) or hasattr(audio, "read"):
        audio = read_audio(str(audio) if isinstance(audio, os.PathLike) else audio)
        if not len(audio):
            return ""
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


def run_whisper_in(model: Any, audio: Any, languages: list[str], beam_size: int) -> tuple[str, str]:
    """``(text, language)`` of 16 kHz samples in one of ``languages``: the likelier one, whatever else it sounds like."""
    _best, _share, every = model.detect_language(audio)
    share = dict(every)
    language = max(languages, key=lambda code: share.get(code, 0.0))
    return run_whisper(model, audio, language, beam_size), language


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
