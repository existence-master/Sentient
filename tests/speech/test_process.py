"""The speech program is a separate process: it gets no secrets, and its crash is only an error (#605)."""

import asyncio
import io
import os
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from sentient.speech import engines, process, protocol, worker
from sentient.speech.errors import SpeechError, SpeechRequestError
from sentient.speech.process import SpeechProgram


async def until(check, seconds: float = 10.0) -> None:
    for _ in range(int(seconds / 0.05)):
        if check():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("it never happened")


@pytest.fixture
async def program(fake_argv):
    p = SpeechProgram(fake_argv)
    yield p
    await p.stop()


async def test_it_starts_when_needed_without_any_secret(program, fake_argv, monkeypatch):
    for name in ("SENTIENT_GATEWAY_TOKEN", "OPENAI_API_KEY", "HTTPS_PROXY", "PYTHONPATH", "LD_LIBRARY_PATH", "SENTIENT_HOME"):
        monkeypatch.setenv(name, "secret-value")
    assert not program.running
    header, _ = await program.call("hear", {"model": "m"}, b"\0" * 100)
    assert header["text"] == "heard 100 bytes" and program.has_loaded("m") and not program.has_loaded("other")
    env = fake_argv.lines()[0]["env"]
    assert "secret-value" not in env.values() and env["HF_HUB_OFFLINE"] == "1"
    _, sound = await program.call("speak", {"text": "hi"})
    assert len(sound) == 960
    assert sum("start" in x for x in fake_argv.lines()) == 1


async def test_a_crash_is_an_error_and_the_next_request_starts_it_again(program, fake_argv):
    await program.call("hear", {"model": "m"}, b"\0\0")
    with pytest.raises(SpeechError, match="try again"):
        await program.call("hear", {}, b"CR")
    assert not program.running and not program.has_loaded("m")
    assert (await program.call("hear", {}, b"\0\0"))[0]["text"] == "heard 2 bytes"
    assert sum("start" in x for x in fake_argv.lines()) == 2


async def test_a_crash_fails_everything_that_was_waiting(program):
    results = await asyncio.gather(*(program.call("hear", {}, b) for b in (b"CR", b"HA", b"HA")), return_exceptions=True)
    assert all(isinstance(r, SpeechError) for r in results)
    assert program._crashes == 1  # it was one crash, not three
    assert (await program.call("hear", {}, b"\0\0"))[0]["text"] == "heard 2 bytes"


async def test_it_does_not_crash_forever(program, fake_argv):
    for _ in range(process.MAX_CRASHES):
        with pytest.raises(SpeechError, match="try again"):
            await program.call("hear", {}, b"CR")
    with pytest.raises(SpeechError, match="keeps stopping"):
        await program.call("hear", {}, b"\0\0")
    assert sum("start" in x for x in fake_argv.lines()) == process.MAX_CRASHES


async def test_output_that_is_not_an_answer_ends_it(program):
    with pytest.raises(SpeechError):
        await program.call("hear", {}, b"NO")
    await until(lambda: not program.running)


async def test_a_program_that_hangs_is_stopped(program):
    with pytest.raises(SpeechError, match="too long"):
        await program.call("hear", {}, b"HA", timeout=0.5)
    assert not program.running


async def test_a_program_that_no_longer_reads_is_stopped_too(program):
    """The pipe is full, so sending never ends: the time limit covers that as well."""
    hangs = asyncio.create_task(program.call("hear", {}, b"HA", timeout=30))
    await until(lambda: program.running and program._child.pending)
    with pytest.raises(SpeechError, match="too long"):
        await asyncio.wait_for(program.call("hear", {}, bytes(8 << 20), timeout=0.5), 10)
    assert not program.running
    with pytest.raises(SpeechError):
        await hangs


async def test_a_program_that_hangs_is_stopped_when_nobody_waits_any_more(program):
    call = asyncio.create_task(program.call("hear", {}, b"HA", timeout=0.6))
    await until(lambda: program.running and program._child.pending)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert program.running
    await until(lambda: not program.running)


async def test_it_still_goes_idle_when_the_caller_left_while_it_started(fake_argv):
    p = SpeechProgram(lambda: [*fake_argv(), "0.5"], idle_s=0.2)
    call = asyncio.create_task(p.call("hear", {}, b"\0\0"))
    await until(fake_argv.lines)  # started, and slow to answer
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    await until(lambda: p.running)
    child = p._child.proc
    await until(lambda: child.poll() is not None)
    assert not p.running and not p._jobs


async def test_a_request_that_is_too_large_leaves_nothing_behind(program):
    await program.call("hear", {}, b"\0\0")
    with pytest.raises(SpeechError, match="too long"):
        await program.call("speak", {"text": "a" * (protocol.MAX_HEADER + 1)})
    assert program.running and not program._child.pending and program._crashes == 0


async def test_it_knows_only_the_models_that_are_still_loaded(program):
    await program.call("hear", {"model": "a"}, b"\0\0")
    await program.call("hear", {"model": "b"}, b"\0\0")
    assert program.has_loaded("b") and not program.has_loaded("a")


async def test_an_answer_that_says_no_is_not_a_crash(program):
    with pytest.raises(SpeechRequestError) as caught:
        await program.call("hear", {}, b"BA")
    assert caught.value.module == "av" and program.running


async def test_it_stops_when_idle_unless_told_to_stay(fake_argv):
    stay = [True]
    p = SpeechProgram(fake_argv, idle_s=0.2, stay=lambda: stay[0])
    await p.call("hear", {}, b"\0\0")
    child = p._child.proc
    await asyncio.sleep(0.7)
    assert p.running
    stay[0] = False
    await until(lambda: child.poll() is not None)
    assert not p.running
    await p.call("hear", {}, b"\0\0")  # and comes back
    await p.stop()


async def test_it_ends_when_the_engine_is_gone(program):
    await program.call("hear", {}, b"\0\0")
    child = program._child
    child.stopping = True
    child.proc.stdin.close()  # what the system does when the engine dies
    await until(lambda: child.proc.poll() is not None)


async def test_a_program_that_cannot_start(tmp_path):
    p = SpeechProgram(lambda: [str(tmp_path / "missing.exe")])
    with pytest.raises(SpeechError, match="couldn't start"):
        await p.call("hear", {}, b"")
    p = SpeechProgram(lambda: [sys.executable, "-c", "raise SystemExit(1)"])
    with pytest.raises(SpeechError, match="couldn't start"):
        await p.call("hear", {}, b"")


# ---------------------------------------------------------------------------- the program's own side
class Segment:
    def __init__(self, text, no_speech=0.0, logprob=0.0):
        self.text, self.no_speech_prob, self.avg_logprob = text, no_speech, logprob


@pytest.fixture
def libraries(monkeypatch, tmp_path):
    """Stand-ins for faster-whisper and Kokoro."""
    seen: dict = {"models": [], "audio": []}

    class WhisperModel:
        def __init__(self, folder, **options):
            seen["models"].append((folder, options))

        def transcribe(self, audio, **options):
            seen["audio"].append((audio, options))
            if isinstance(audio, io.BytesIO) and audio.getvalue() == b"broken":
                raise ValueError("can't decode")
            return iter([Segment(" Hello there. "), Segment("Thank you.", 0.9, -2.0)]), None

    class Kokoro:
        def __init__(self, model, voices):
            seen["kokoro"] = (model, voices)

        def get_voices(self):
            return ["af_heart", "bf_emma"]

        def create(self, text, voice, speed, lang):
            seen["said"] = (text, voice, speed, lang)
            return np.array([0.0, 0.5, 2.0], dtype=np.float32), 24000

    def read_audio(source):
        if source.read() == b"broken":
            raise ValueError("not a sound file")
        return np.zeros(160, dtype=np.float32)

    monkeypatch.setattr(engines, "read_audio", read_audio)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=WhisperModel))
    monkeypatch.setitem(sys.modules, "kokoro_onnx", types.SimpleNamespace(Kokoro=Kokoro))
    seen["folder"] = tmp_path / "base"
    seen["folder"].mkdir()
    (seen["folder"] / "model.bin").write_bytes(b"x")
    return seen


def ask(*requests: tuple[dict, bytes]) -> list[tuple[dict, bytes]]:
    sent = io.BytesIO(b"".join(protocol.encode({**h, "id": i}, b) for i, (h, b) in enumerate(requests)))
    got = io.BytesIO()
    w = worker.Worker(sent, got)
    w.serve()
    w._hear.shutdown(wait=True)
    w._speak.shutdown(wait=True)
    got.seek(0)
    answers = []
    while (frame := protocol.read_frame(got)) is not None:
        answers.append(frame)
    return sorted(answers, key=lambda a: a[0]["id"])


def test_the_worker_hears_and_speaks(libraries):
    folder = str(libraries["folder"])
    pcm = np.array([0, 16384], dtype="<i2").tobytes()
    hello, heard, from_file, said, broken, unknown = ask(
        ({"op": "hello"}, b""),
        ({"op": "hear", "model": folder, "kind": "pcm", "language": "en", "beam": 1}, pcm),
        ({"op": "hear", "model": folder, "kind": "file", "language": None, "beam": 5}, b"RIFF"),
        ({"op": "speak", "model": "m.onnx", "voices": "v.bin", "voice": "bf_emma", "speed": 1.2, "text": "Hi"}, b""),
        ({"op": "hear", "model": folder, "kind": "file"}, b"broken"),
        ({"op": "reboot"}, b""),
    )
    assert hello[0]["protocol"] == worker.PROTOCOL
    assert heard[0]["text"] == from_file[0]["text"] == "Hello there."  # not the "Thank you." heard in noise
    assert np.frombuffer(said[1], dtype="<i2").tolist() == [0, 16384, 32767] and said[0]["rate"] == 24000
    assert libraries["said"] == ("Hi", "bf_emma", 1.2, "en-gb")
    assert broken[0]["ok"] is False and unknown[0]["ok"] is False
    assert len(libraries["models"]) == 1 and libraries["models"][0][1]["local_files_only"] is True
    assert [o["beam_size"] for _, o in libraries["audio"][1:3]] == [1, 5]


def test_the_worker_says_which_models_it_still_has(libraries, tmp_path):
    folders = []
    for name in ("one", "two", "three"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.bin").write_bytes(b"x")
        folders.append(str(tmp_path / name))
    answers = ask(*(({"op": "hear.load", "model": f}, b"") for f in folders))
    assert [a["loaded"] for a, _ in answers] == [folders[:1], folders[:2], folders[1:]]


def test_the_worker_never_looks_a_model_up_by_name(libraries):
    [(answer, _)] = ask(({"op": "hear.load", "model": "base"}, b""))
    assert answer["ok"] is False and libraries["models"] == []


def test_the_protocol_refuses_anything_else():
    assert protocol.read_frame(io.BytesIO()) is None
    for data in (b"hello\n" * 10, protocol.encode({"a": 1})[:-1], protocol.HEAD.pack(protocol.MAGIC, 1 << 30, 0),
                 protocol.HEAD.pack(protocol.MAGIC, 2, 0) + b"[]"):
        with pytest.raises(protocol.ProtocolError):
            protocol.read_frame(io.BytesIO(data))
    with pytest.raises(protocol.ProtocolError):
        protocol.encode({}, bytes(protocol.MAX_BODY + 1))


def test_the_program_package_stays_light():
    """The program is frozen from it: it must not pull in the engine, its keychain or its settings."""
    import subprocess

    code = "import sys, sentient.speech.worker as w; print(sorted(m for m in sys.modules if m.startswith('sentient')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "PYTHONPATH": os.getcwd()})
    assert out.stdout.strip() == str(["sentient", "sentient.speech", "sentient.speech.engines", "sentient.speech.protocol",
                                      "sentient.speech.worker"]), out.stderr


def test_a_library_may_look_at_the_standard_streams_while_the_program_waits():
    """On Windows a question about the stdin pipe waits for the read on it, and DLLs ask while they load: the finished
    program hung on its first request."""
    code = """
import ctypes, os, sys, threading
sys.path.insert(0, sys.argv[1])
from sentient.speech import worker
reader, writer = worker.private_streams()
threading.Thread(target=reader.read, args=(1,), daemon=True).start()
threading.Event().wait(0.3)
print("a library prints")
os.write(1, b"so does its C code")
if sys.platform == "win32":
    k = ctypes.WinDLL("kernel32")
    k.GetStdHandle.restype = ctypes.c_void_p
    for number in (-10, -11):
        k.GetFileType(ctypes.c_void_p(k.GetStdHandle(ctypes.c_ulong(number & 0xFFFFFFFF))))
os.fstat(0)
assert os.read(0, 1) == b""
writer.write(b"frame")
writer.flush()
os._exit(0)
"""
    root = str(Path(__file__).parents[2])
    child = subprocess.Popen([sys.executable, "-c", code, root], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
    try:
        assert child.wait(timeout=30) == 0, child.stderr.read()
        assert child.stdout.read() == b"frame"
    finally:
        child.kill()
        for stream in (child.stdin, child.stdout, child.stderr):
            stream.close()


@pytest.fixture
async def full_pool():
    """Every thread that ``asyncio.to_thread`` can use is taken by something else that doesn't end."""
    loop, release = asyncio.get_running_loop(), threading.Event()
    pool = ThreadPoolExecutor()  # as large as the one asyncio makes for itself
    loop.set_default_executor(pool)
    for _ in range(pool._max_workers):
        loop.run_in_executor(None, release.wait)
    yield pool._max_workers
    release.set()


async def test_many_requests_to_a_program_that_no_longer_reads_all_end(program):
    """A real pipe that is full: the first request makes the program sleep, the others are larger than the pipe, and
    there are more of them than asyncio has threads."""
    await program.call("hear", {}, b"\0\0")
    pid = program.pid
    many = min(32, (os.cpu_count() or 1) + 4) + 8
    calls = [program.call("hear", {}, b"HA" + bytes(256 << 10), timeout=1.0) for _ in range(many)]
    results = await asyncio.wait_for(asyncio.gather(*calls, return_exceptions=True), 10)
    assert all(isinstance(r, SpeechError) for r in results), results
    assert program.pid != pid and not program.running
    assert (await program.call("hear", {}, b"\0\0"))[0]["text"] == "heard 2 bytes"  # and it is back


async def test_it_needs_no_thread_of_the_shared_pool(program, full_pool):
    async with asyncio.timeout(20):
        assert (await program.call("hear", {}, b"\0\0"))[0]["text"] == "heard 2 bytes"
        with pytest.raises(SpeechError, match="too long"):
            await program.call("hear", {}, b"HA" + bytes(1 << 20), timeout=0.5)
        assert not program.running
        await program.call("hear", {}, b"\0\0")
        await program.stop()
        assert not program.running


async def test_stopping_also_stops_what_is_only_starting(fake_argv):
    """Requests that wait for the program when it is stopped don't bring it back afterwards."""
    p = SpeechProgram(lambda: [*fake_argv(), "1"], idle_s=60)
    calls = [asyncio.create_task(p.call("hear", {}, b"\0\0")) for _ in range(3)]
    await until(fake_argv.lines)  # the first is starting it, the others wait for that
    await asyncio.wait_for(p.stop(), 10)
    results = await asyncio.wait_for(asyncio.gather(*calls, return_exceptions=True), 10)
    assert all(isinstance(r, SpeechError) for r in results), results
    await asyncio.sleep(1.5)
    assert not p.running and not p._jobs and p._crashes == 0
    assert sum("start" in x for x in fake_argv.lines()) == 1
    assert (await p.call("hear", {}, b"\0\0"))[0]["text"] == "heard 2 bytes"  # asked again: it starts again
    await p.stop()


async def test_a_request_from_before_the_stop_does_not_start_it_again(fake_argv):
    """The request asked for the program first, but its turn comes only after the stop."""
    p = SpeechProgram(fake_argv, idle_s=60)
    real, turn = p._argv, threading.Event()

    def late():
        turn.wait(10)
        return real()

    p._argv = late
    call = asyncio.create_task(p.call("hear", {}, b"\0\0"))
    await asyncio.sleep(0.2)
    stop = asyncio.create_task(p.stop())
    await asyncio.sleep(0.2)
    turn.set()
    await asyncio.wait_for(stop, 10)
    with pytest.raises(SpeechError):
        await call
    assert not p.running
    p._argv = real
    assert (await p.call("hear", {}, b"\0\0"))[0]["text"] == "heard 2 bytes"
    await p.stop()


async def test_stopping_does_not_wait_for_a_slow_start(fake_argv):
    p = SpeechProgram(lambda: [*fake_argv(), "8"], idle_s=60)
    call = asyncio.create_task(p.call("hear", {}, b"\0\0"))
    await until(fake_argv.lines)
    await asyncio.wait_for(p.stop(), 4)
    with pytest.raises(SpeechError):
        await call
    assert not p.running and not p._jobs and p._crashes == 0
