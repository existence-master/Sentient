"""The speech program's side: read requests from stdin, turn sound into text and text into sound, answer on stdout.

It runs as ``sentient-speech`` (packaging/speech_entry.py). It gets the folder of a model with every request and
never touches the network, Sentient's data or its keys. Listening and speaking each have one thread, so a long reply
doesn't hold up what you say next. It ends when the engine closes its stdin, whatever it is doing.

Requests ``{id, op, ...}`` and their answers ``{id, ok: true, ...}`` or ``{id, ok: false, error, kind}``:

- ``hello`` -> ``{protocol}``
- ``hear.load`` ``{model}`` and ``hear`` ``{model, kind: "pcm"|"file", language, beam}`` + the sound (PCM16 mono at
  16 kHz, or a whole audio file) -> ``{text}``
- ``speak.load`` ``{model, voices, voice}`` and ``speak`` ``{model, voices, voice, speed, text}`` -> ``{rate}`` + PCM16

Every answer also has ``loaded``: the models now in memory, by the path in ``model``.
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, BinaryIO

from sentient.speech import engines
from sentient.speech.protocol import ProtocolError, read_frame, write_frame

log = logging.getLogger("sentient-speech")

PROTOCOL = 1
KEEP_WHISPER = 2  # voice chats and the wake word may use two sizes


def _load_whisper(folder: str) -> Any:
    if not os.path.isfile(os.path.join(folder, "model.bin")):  # a name here would make faster-whisper look online
        raise FileNotFoundError("the speech model is not in its folder")
    from faster_whisper import WhisperModel

    model = WhisperModel(folder, device="cpu", compute_type="int8", cpu_threads=engines.cpu_threads(),
                         local_files_only=True)
    with contextlib.suppress(Exception):
        engines.warm_up_whisper(model)
    return model


def _load_kokoro(model: str, voices: str, voice: str) -> Any:
    from kokoro_onnx import Kokoro

    kokoro = Kokoro(model, voices)
    with contextlib.suppress(Exception):
        engines.warm_up_kokoro(kokoro, voice)
    return kokoro


class Worker:
    def __init__(self, reader: BinaryIO, writer: BinaryIO):
        self._reader = reader
        self._writer = writer
        self._write_lock = threading.Lock()
        self._whisper: OrderedDict[str, Any] = OrderedDict()
        self._kokoro: tuple[tuple[str, str], Any] | None = None
        self._hear = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hear")
        self._speak = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speak")
        self._ops: dict[str, tuple[ThreadPoolExecutor | None, Callable[[dict[str, Any], bytes], tuple[dict[str, Any], bytes]]]] = {
            "hello": (None, lambda _req, _body: ({"protocol": PROTOCOL}, b"")),
            "hear.load": (self._hear, self._do_hear_load),
            "hear": (self._hear, self._do_hear),
            "speak.load": (self._speak, self._do_speak_load),
            "speak": (self._speak, self._do_speak),
        }

    # ---------------------------------------------------------------- the work
    def _model(self, folder: str) -> Any:
        model = self._whisper.get(folder)
        if model is None:
            while len(self._whisper) >= KEEP_WHISPER:
                self._whisper.popitem(last=False)
            model = self._whisper[folder] = _load_whisper(folder)
        self._whisper.move_to_end(folder)
        return model

    def _do_hear_load(self, req: dict[str, Any], _body: bytes) -> tuple[dict[str, Any], bytes]:
        self._model(str(req["model"]))
        return {}, b""

    def _do_hear(self, req: dict[str, Any], body: bytes) -> tuple[dict[str, Any], bytes]:
        import numpy as np

        model = self._model(str(req["model"]))
        audio: Any = io.BytesIO(body)
        if req.get("kind") != "file":
            audio = np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0
            if req.get("languages"):  # spoken translation (#187)
                text, language = engines.run_whisper_in(model, audio, [str(c) for c in req["languages"]], int(req.get("beam") or 1))
                return {"text": text, "language": language}, b""
        return {"text": engines.run_whisper(model, audio, req.get("language") or None, int(req.get("beam") or 1))}, b""

    def _voice(self, req: dict[str, Any]) -> Any:
        key = (str(req["model"]), str(req["voices"]))
        if self._kokoro is None or self._kokoro[0] != key:
            self._kokoro = None  # free the old one first
            self._kokoro = (key, _load_kokoro(*key, str(req.get("voice") or "")))
        return self._kokoro[1]

    def _do_speak_load(self, req: dict[str, Any], _body: bytes) -> tuple[dict[str, Any], bytes]:
        self._voice(req)
        return {}, b""

    def _do_speak(self, req: dict[str, Any], _body: bytes) -> tuple[dict[str, Any], bytes]:
        import numpy as np

        audio, rate = engines.run_kokoro(self._voice(req), str(req["text"]), str(req.get("voice") or ""),
                                         float(req.get("speed") or 1.0))
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        return {"rate": int(rate)}, np.clip(np.round(samples * 32768.0), -32768, 32767).astype("<i2").tobytes()

    # ---------------------------------------------------------------- the loop
    def _answer(self, header: dict[str, Any], body: bytes = b"") -> None:
        with self._write_lock:
            loaded = [*self._whisper, *([self._kokoro[0][0]] if self._kokoro else [])]
            write_frame(self._writer, {**header, "loaded": loaded}, body)

    def _run(self, fn: Callable[..., tuple[dict[str, Any], bytes]], req: dict[str, Any], body: bytes) -> None:
        try:
            answer, out = fn(req, body)
            self._answer({**answer, "id": req.get("id"), "ok": True}, out)
        except OSError as exc:
            if isinstance(exc, BrokenPipeError):
                return  # the engine is gone; the loop ends too
            self._fail(req, exc)
        except Exception as exc:
            self._fail(req, exc)

    def _fail(self, req: dict[str, Any], exc: Exception) -> None:
        # what went wrong, never what was said
        log.warning("%s failed: %s", req.get("op"), type(exc).__name__)
        with contextlib.suppress(Exception):
            self._answer({"id": req.get("id"), "ok": False, "kind": type(exc).__name__,
                          "module": type(exc).__module__.split(".")[0], "error": str(exc)[:500]})

    def serve(self) -> None:
        """Until the engine closes the stream (or sends something that isn't a request)."""
        while True:
            frame = read_frame(self._reader)
            if frame is None:
                return
            req, body = frame
            pool, fn = self._ops.get(str(req.get("op")), (None, None))
            if fn is None:
                self._answer({"id": req.get("id"), "ok": False, "kind": "ValueError", "error": "unknown request"})
            elif pool is None:
                self._run(fn, req, body)
            else:
                pool.submit(self._run, fn, req, body)


def private_streams() -> tuple[BinaryIO, BinaryIO]:
    """The pipes to the engine, on file descriptors nothing else knows.

    Libraries print, and only frames may go to the engine, so fd 1 becomes stderr. And fd 0 becomes an empty file:
    on Windows, asking anything about a pipe waits until a read on it is over, and a library does ask about the
    standard input while it loads. It would hang for as long as this program waits for the next request.
    """
    reader, writer = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    os.dup2(2, 1)
    if sys.platform == "win32":  # what GetStdHandle gives to libraries with a C runtime of their own
        import ctypes
        import msvcrt

        kernel32 = ctypes.WinDLL("kernel32")
        for number, fd in ((-10, 0), (-11, 1)):
            kernel32.SetStdHandle(ctypes.c_ulong(number & 0xFFFFFFFF), ctypes.c_void_p(msvcrt.get_osfhandle(fd)))
    sys.stdin, sys.stdout = open(os.devnull, encoding="utf-8"), sys.stderr  # noqa: SIM115
    return reader, writer


def main() -> None:
    if sys.stdin is None or sys.stdin.isatty():
        sys.stderr.write("sentient-speech is a part of Sentient and only works when Sentient starts it.\n")
        raise SystemExit(64)
    reader, writer = private_streams()
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, format="%(message)s")
    code = 0
    try:
        Worker(reader, writer).serve()
    except ProtocolError as exc:
        log.error("%s", exc)
        code = 65
    # not sys.exit(): that would wait for a transcription nobody is listening to any more
    sys.stderr.flush()
    os._exit(code)
