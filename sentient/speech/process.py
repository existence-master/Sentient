"""The engine's side of the speech program: start it when needed, talk to it, stop it.

It is a child process with a clean environment (no keys, no gateway token) and no network port: requests go to its
stdin and answers come back on its stdout. When it crashes, every request it was working on fails with a plain
sentence and the next one starts it again. When nothing was asked for a while it is stopped, which gives the memory of
the speech models back. When the engine stops, or dies, its stdin closes and it ends by itself.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from sentient.speech.errors import SpeechError, SpeechRequestError
from sentient.speech.protocol import ProtocolError, encode, read_frame

log = logging.getLogger(__name__)

CREATE_NO_WINDOW = 0x08000000
IDLE_S = 600.0  # stop after this long without a request
START_TIMEOUT_S = 90.0  # a virus scanner may read the whole program the first time it starts
MAX_CRASHES = 3  # in a row, then wait
CRASH_PAUSE_S = 60.0

STOPPED = "Speech stopped working and starts again the next time you use it. Please try again."
KEEPS_STOPPING = (
    "Speech keeps stopping on this computer. Try again in a minute. If it goes on, remove the speech pack in "
    "Settings > Voice and download it again."
)

# What a program needs from the system to start. Everything else is dropped: API keys, the gateway token, proxies,
# PYTHON* and the library paths of the frozen engine.
_KEEP_ENV = {
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "OS", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "PROCESSOR_IDENTIFIER", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TZ",
}


def clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in _KEEP_ENV}
    # it has every file it needs; nothing in it may look for one online
    env.update({"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "ORT_DISABLE_TELEMETRY": "1"})
    return env


async def _in_thread(func: Callable[..., Any], *args: Any) -> Any:
    """``asyncio.to_thread`` with a thread of its own. The shared pool can be full, of anything, and stopping a program
    that hangs must not wait for a free place in it. Nor does the engine wait for this thread when it ends."""
    future: Future = Future()

    def run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            result = func(*args)
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    threading.Thread(target=run, name="sentient-speech", daemon=True).start()
    return await asyncio.wrap_future(future)


class _Child:
    """One running program: its process, its pending requests and what it has loaded."""

    def __init__(self, argv: list[str]):
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=clean_env(),
            cwd=str(Path(argv[0]).parent),
            creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        self.pending: dict[int, Future] = {}
        self.loaded: set[str] = set()
        self.alive = True
        self.stopping = False
        self.counted = False  # as one crash, however many requests it took with it
        self._lock = threading.Lock()
        self._out: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()  # for the one thread that writes
        self._next_id = 0
        threading.Thread(target=self._write, name="sentient-speech-in", daemon=True).start()
        threading.Thread(target=self._read, name="sentient-speech-out", daemon=True).start()
        threading.Thread(target=self._log, name="sentient-speech-err", daemon=True).start()

    def _read(self) -> None:
        reason = "it ended"
        try:
            while (frame := read_frame(self.proc.stdout)) is not None:  # type: ignore[arg-type]
                header, body = frame
                with self._lock:
                    future = self.pending.pop(header.get("id"), None)  # type: ignore[arg-type]
                if future is not None and future.set_running_or_notify_cancel():
                    future.set_result((header, body))
        except (ProtocolError, OSError, ValueError) as exc:
            reason = str(exc)
        with self._lock:
            self.alive = False
            waiting, self.pending = list(self.pending.values()), {}
        self._out.put(None)
        self.kill()
        if not self.stopping:
            log.warning("the speech program stopped (%s, code %s)", reason, self.proc.poll())
        for future in waiting:
            if future.set_running_or_notify_cancel():
                future.set_exception(SpeechError(STOPPED))

    def _log(self) -> None:
        for line in self.proc.stderr or ():
            text = line.decode("utf-8", "replace").rstrip()
            if text:
                log.info("speech program: %s", text[:500])

    def _write(self) -> None:
        """Waits here, and only here, when the program doesn't read. Ending the program ends the wait."""
        while (frame := self._out.get()) is not None:
            try:
                self.proc.stdin.write(frame)  # type: ignore[union-attr]
                self.proc.stdin.flush()  # type: ignore[union-attr]
            except (OSError, ValueError):
                log.debug("the speech program did not take the request; its reader reports the crash")
                self.kill()
                return
            del frame  # what was said is not kept until the next request

    def send(self, header: dict[str, Any], body: bytes) -> Future:
        """Hands over the request and returns at once."""
        future: Future = Future()
        with self._lock:
            if not self.alive:
                raise SpeechError(STOPPED)
            self._next_id += 1
            frame = encode({**header, "id": self._next_id}, body)  # refuses what is too large
            self.pending[self._next_id] = future
            self._out.put(frame)
        return future

    def kill(self) -> None:
        self.alive = False
        with contextlib.suppress(OSError):
            self.proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=5)

    def stop(self) -> None:
        """Ends the program and waits until it is gone, so its files can be deleted."""
        self.stopping = True
        self.kill()


class SpeechProgram:
    """``argv`` gives the command to start, or raises ``SpeechError`` when the pack isn't there. ``stay`` says whether
    to keep it running however long it is idle (``voice.preload_on_start``)."""

    def __init__(self, argv: Callable[[], list[str]], *, idle_s: float = IDLE_S, stay: Callable[[], bool] = lambda: False):
        self._argv = argv
        self._idle_s = idle_s
        self._stay = stay
        self._child: _Child | None = None
        self._starting: _Child | None = None
        self._epoch = 0  # counts the stops
        self._lock = threading.Lock()  # around the three above, which the starting thread sets too
        self._start_lock = asyncio.Lock()
        self._idle_timer: asyncio.TimerHandle | None = None
        self._jobs: set[asyncio.Future] = set()
        self._crashes = 0
        self._crashed_at = 0.0

    @property
    def running(self) -> bool:
        return self._child is not None and self._child.alive

    @property
    def pid(self) -> int | None:
        return self._child.proc.pid if self.running and self._child else None

    def has_loaded(self, key: str) -> bool:
        """Whether the program has this model in memory (its folder or file), as of its last answer."""
        return self.running and self._child is not None and key in self._child.loaded

    async def _ready(self, epoch: int) -> _Child:
        """The running program, started if needed. A request from before a ``stop`` doesn't bring it back."""
        async with self._start_lock:
            if epoch != self._epoch:
                raise SpeechError(STOPPED)
            if self._child is not None and self._child.alive:
                return self._child
            return await _in_thread(self._start, epoch)

    def _start(self, epoch: int) -> _Child:
        if self._crashes >= MAX_CRASHES and time.monotonic() - self._crashed_at < CRASH_PAUSE_S:
            raise SpeechError(KEEPS_STOPPING)
        argv = self._argv()
        try:
            child = _Child(argv)
        except OSError as exc:
            self._count_crash()
            raise SpeechError(
                "The speech pack couldn't start. Remove it in Settings > Voice and download it again."
            ) from exc
        with self._lock:
            wanted = epoch == self._epoch
            if wanted:
                self._starting = child  # so that ``stop`` can end it
        try:
            if wanted:
                child.send({"op": "hello"}, b"").result(timeout=START_TIMEOUT_S)
        except (SpeechError, TimeoutError) as exc:
            child.stop()
            if epoch == self._epoch:
                self._count_crash()
                raise SpeechError(
                    "The speech pack couldn't start. Try again, or remove it in Settings > Voice and download it again."
                ) from exc
        with self._lock:
            if self._starting is child:
                self._starting = None
            if epoch == self._epoch:
                self._child = child
                return child
        child.stop()
        raise SpeechError(STOPPED)

    def _count_crash(self, child: _Child | None = None) -> None:
        if child is not None:
            if child.counted:
                return
            child.counted = True
        self._crashes += 1
        self._crashed_at = time.monotonic()

    async def call(self, op: str, params: dict[str, Any], body: bytes = b"", *, timeout: float = 120.0) -> tuple[dict[str, Any], bytes]:
        """One request. When the caller stops waiting, it still runs to its end or its ``timeout``: the program can't
        be interrupted, and one that hangs has to be noticed."""
        self._cancel_idle()
        job = asyncio.ensure_future(self._request({**params, "op": op}, body, timeout, self._epoch))
        self._jobs.add(job)
        job.add_done_callback(self._ended)
        return await asyncio.shield(job)

    def _ended(self, job: asyncio.Future) -> None:
        self._jobs.discard(job)
        if not job.cancelled():
            job.exception()  # nobody may be waiting for it any more
        if not self._jobs:
            self._plan_idle()

    async def _request(self, header: dict[str, Any], body: bytes, timeout: float, epoch: int) -> tuple[dict[str, Any], bytes]:
        child = await self._ready(epoch)
        try:
            async with asyncio.timeout(timeout):  # sending too: a program that hangs doesn't read either
                answer, sound = await asyncio.wrap_future(child.send(header, body))
        except TimeoutError as exc:
            await _in_thread(child.stop)  # nothing after this would be answered either
            self._count_crash(child)
            raise SpeechError("Speech took too long and was stopped. Please try again.") from exc
        except ProtocolError as exc:
            raise SpeechError("This is too long to do in one go.") from exc
        except SpeechError:
            if not child.stopping:
                self._count_crash(child)
            raise
        self._crashes = 0
        child.loaded = set(answer.get("loaded") or ())
        if not answer.get("ok"):
            raise SpeechRequestError(str(answer.get("error") or "it failed"), str(answer.get("kind") or ""),
                                     str(answer.get("module") or ""))
        return answer, sound

    # ---------------------------------------------------------------- idle and stop
    def _cancel_idle(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _plan_idle(self) -> None:
        self._cancel_idle()
        if self.running and self._idle_s > 0:
            self._idle_timer = asyncio.get_running_loop().call_later(self._idle_s, self._idle)

    def _idle(self) -> None:
        self._idle_timer = None
        child = self._child
        if child is None or not child.alive:
            return
        if child.pending or self._stay():
            self._plan_idle()
            return
        log.info("stopping the speech program: nothing to do for %.0f s", self._idle_s)
        self._child = None
        threading.Thread(target=child.stop, name="sentient-speech-stop", daemon=True).start()

    async def stop(self) -> None:
        """Ends the program, also one that is only starting, and what was asked of it. A later request starts it again."""
        self._cancel_idle()
        jobs = set(self._jobs)
        with self._lock:
            self._epoch += 1
            children = [c for c in (self._child, self._starting) if c is not None]
            self._child = self._starting = None
        for child in children:
            await _in_thread(child.stop)
        if jobs:
            await asyncio.wait(jobs, timeout=5)
