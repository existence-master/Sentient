"""Reading a sound file for the recogniser."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from sentient.speech import engines

SOUND = Path(__file__).parents[2] / "packaging" / "speech_check.flac"


@pytest.mark.parametrize("as_file", [True, False])
def test_reads_a_sound_file(as_file):
    pytest.importorskip("av")
    source = io.BytesIO(SOUND.read_bytes()) if as_file else str(SOUND)
    samples = engines.read_audio(source)
    assert len(samples) == pytest.approx(2.79 * 16000, rel=0.01)
    assert samples.dtype == "float32"
    assert 0.05 < abs(samples).max() <= 1.0


def test_resamples_stereo():
    pytest.importorskip("av")
    sf = pytest.importorskip("soundfile")
    np = pytest.importorskip("numpy")
    tone = 0.5 * np.sin(np.arange(48000) * 2 * np.pi * 440 / 48000)
    buf = io.BytesIO()
    sf.write(buf, np.stack([tone, tone], axis=1), 48000, format="WAV")
    buf.seek(0)
    samples = engines.read_audio(buf)
    assert len(samples) == pytest.approx(16000, abs=50)
    assert abs(samples).max() == pytest.approx(0.5, abs=0.05)


def test_the_recogniser_gets_samples_not_a_file():
    """faster-whisper opens files with an option that PyAV 19 no longer has."""
    pytest.importorskip("av")
    got = []

    class Model:
        def transcribe(self, audio, **_):
            got.append(audio)
            return [], None

    assert engines.run_whisper(Model(), io.BytesIO(SOUND.read_bytes()), None, 1) == ""
    assert got[0].dtype == "float32"
