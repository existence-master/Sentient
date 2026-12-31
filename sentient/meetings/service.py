"""Meeting notes (#160, docs/API.md section 25): record a call on this computer, without a bot joining it.

The desktop app sends two streams while the user records: ``you`` (the microphone) and ``others`` (the sound the
computer plays, so everyone else on the call). That gives who said it for free, without guessing voices.

Audio stays in memory: it is cut at pauses, turned into text on this computer (never by a cloud service, whatever
voice chats use) and forgotten. Only the text is saved. Nothing is recorded unless the user pressed Record for this
meeting; the microphone shows in the title bar and the tray the whole time (section 24), and Turn off there, Stop
everything, or a client that went away ends it. Paired smart glasses can record too (socket.py, #171).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from sentient.llm.jobs import detached
from sentient.llm.provider import PlainProviderError
from sentient.meetings import notes
from sentient.services import Service, cancel_tasks
from sentient.store.db import new_id, now_iso
from sentient.voice.base import VoiceError
from sentient.voice.vad import EnergyVAD

log = logging.getLogger(__name__)

PLUGIN_ID = "meetings"
SAMPLE_RATE = 16000
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000
SLICE_MS = 100  # how exactly a line's time is known
PREROLL_MS = 300
MAX_CHUNK_BYTES = 60_000 * BYTES_PER_MS  # one upload: at most a minute
MAX_WAITING_BYTES = 256 * 1024 * 1024  # over two hours of speech not turned into text yet
SILENT_CLIENT_S = 45  # no audio for this long: the app that recorded is gone
BUSY = ("transcribing", "summarizing")
Track = Literal["you", "others"]
TRACKS: tuple[Track, ...] = ("you", "others")


OVER = "This recording has already ended."
STOPPED = "Stopped before the notes were written."


class MeetingError(RuntimeError):
    """A plain sentence for the user. ``status`` is the HTTP status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def make_vad() -> EnergyVAD:
    # Calls are quieter and more even than somebody talking to Sentient, and a longer pause between two sentences
    # is normal: fewer, longer pieces are also turned into text better.
    return EnergyVAD(
        SAMPLE_RATE, silence_ms=1000, min_speech_ms=250, max_utterance_ms=28_000, preroll_ms=PREROLL_MS,
        min_start_rms=0.006, min_stop_rms=0.003,
    )


@dataclass
class Recording:
    id: str
    started: float
    vads: dict[str, EnergyVAD] = field(default_factory=lambda: {t: make_vad() for t in TRACKS})
    speech_from: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TRACKS, 0))
    clock: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TRACKS, 0))  # ms heard up to, per track
    queue: asyncio.Queue[tuple[str, int, int, bytes] | None] = field(default_factory=asyncio.Queue)
    waiting: int = 0  # bytes of speech not turned into text yet
    heard: float = field(default_factory=time.monotonic)
    last_at: dict[str, int] = field(default_factory=lambda: dict.fromkeys(TRACKS, -1))  # the newest piece's time
    worker: asyncio.Task | None = None
    node_id: str | None = None  # the paired device that records it (#171)
    begun: asyncio.Event = field(default_factory=asyncio.Event)  # saved and on the microphone indicator, or it failed
    ended: asyncio.Event = field(default_factory=asyncio.Event)


class MeetingService(Service):
    name = "meetings"

    def __init__(self, app: Any):
        super().__init__(app)
        self.recording: Recording | None = None
        self._finishing: dict[str, asyncio.Task] = {}  # meeting id: writing down the rest, then the summary
        self._making_task = asyncio.Lock()  # two presses on one button make one task

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        # a meeting the last run of the engine didn't finish: its text so far is there, its audio is gone
        await self.app.store.execute(
            "UPDATE meetings SET status='stopped', ended_at=COALESCE(ended_at, ?), error=? "
            "WHERE status IN ('recording', 'transcribing', 'summarizing')",
            (now_iso(), "Sentient closed before this meeting was finished. What was written down until then is here."),
        )
        await self._apply_visibility()
        self.run_every(5, self._check_recording, name="check", initial_delay=5)
        self._loops.append(asyncio.create_task(self._unlink_deleted_tasks(), name="meetings:tasks"))

    async def stop(self) -> None:
        await self.halt()
        await super().stop()

    async def halt(self) -> int:
        """Stop everything: the microphone goes off, and nothing more is written down or summarized. What there is
        stays, and the user can ask for the summary later."""
        rec, self.recording = self.recording, None
        if rec is not None:
            rec.ended.set()
        ended = list(self._finishing)
        count = await cancel_tasks(set(self._finishing.values()))
        if rec is not None:
            self.app.sensors.end(self._sensor(rec.id))
            if rec.worker is not None:
                count += await cancel_tasks({rec.worker})
            ended.append(rec.id)
        for meeting_id in ended:
            await self._set(
                meeting_id, status="stopped", error=STOPPED,
                **({"ended_at": now_iso()} if rec is not None and rec.id == meeting_id else {}),
            )
        return count

    async def _apply_visibility(self) -> None:
        """The tools are there once there is a meeting to look up."""
        from sentient.meetings.tools import MeetingsPlugin

        row = await self.app.store.fetchone("SELECT 1 AS x FROM meetings WHERE status != 'recording' LIMIT 1")
        known = self.app.registry.plugin(PLUGIN_ID) is not None
        if row and not known:
            self.app.registry.register(MeetingsPlugin())
        elif not row and known:
            self.app.registry.unregister(PLUGIN_ID)

    # ------------------------------------------------------------------ recording
    @staticmethod
    def _sensor(meeting_id: str) -> str:
        return f"meeting:{meeting_id}"

    async def begin(self, title: str = "", *, others: bool = True, device: dict | None = None) -> dict:
        """``device``: the paired device that records it (its Node); this computer when None."""
        if self.recording is not None:
            raise MeetingError("A meeting is already being recorded.", 409)
        if getattr(self.app, "stopped", False) is True:
            raise MeetingError("Sentient is stopped. Resume it first.", 409)
        meeting_id = new_id()
        device = device or {}
        rec = self.recording = Recording(meeting_id, time.monotonic(), node_id=device.get("node_id"))  # before the first await: only one at a time
        # also before it, so that whatever ends it while it is being saved finds everything to end
        rec.worker = asyncio.create_task(self._write_down(rec), name="meetings:write", context=detached("background", requested=True))
        title = " ".join(title.split())[:120]
        try:
            await self.app.store.execute(
                "INSERT INTO meetings(id, title, named, status, started_at, others, device) VALUES(?,?,?,?,?,?,?)",
                (meeting_id, title, int(bool(title)), "recording", now_iso(), int(others), device.get("name")),
            )
        except BaseException:
            if self.recording is rec:
                self.recording = None
            rec.worker.cancel()
            rec.begun.set()
            raise
        if self.recording is not rec:  # ended in between
            rec.begun.set()
            if getattr(self.app, "stopped", False) is True:
                await self._set(meeting_id, status="stopped", ended_at=now_iso(), error=STOPPED)
                raise MeetingError("Sentient is stopped. Resume it first.", 409)
            raise MeetingError(OVER, 409)
        self.app.sensors.start(
            self._sensor(meeting_id), "mic", device_id=device.get("node_id") or "desktop",
            device=device.get("name") or "This computer", device_kind=device.get("kind") or "desktop",
            purpose="Recording a conversation" if device else "Recording a meeting", stop=lambda: self._turn_off(meeting_id),
        )
        rec.begun.set()
        self._publish(meeting_id)
        meeting = await self.get(meeting_id)
        if meeting is None:  # deleted already
            raise MeetingError(OVER, 409)
        return meeting

    async def capture(self, device: dict | None, resume: str = "") -> Recording:
        """A device records a conversation (#171). ``resume``: the one it was recording when it lost its connection. When
        that has ended meanwhile, nothing is recorded: only the person wearing the device starts a new one."""
        node_id = (device or {}).get("node_id")
        rec = self.recording
        if rec is not None and rec.node_id is not None and rec.node_id == node_id and resume in ("", rec.id):
            await rec.begun.wait()  # a second connection can come while the first one is still starting it
        elif resume:
            raise MeetingError(OVER, 409)
        else:
            meeting = await self.begin(others=False, device=device)
            rec = self.recording
            if rec is not None and rec.id != meeting["id"]:  # it ended already, and this one is somebody else's
                rec = None
            # removed since it connected: from here on forget_device ends it, before here nothing did
            if rec is not None and node_id and await self.app.nodes.get_node(node_id) is None:
                await self.end(rec.id)
        if rec is None or self.recording is not rec:
            raise MeetingError(OVER, 409)
        rec.heard = time.monotonic()
        return rec

    async def forget_device(self, node_id: str) -> None:
        """The user removed the device: what it is recording ends there."""
        if self.recording is not None and self.recording.node_id == node_id:
            await self.end(self.recording.id)

    async def _turn_off(self, meeting_id: str) -> bool:
        await self.end(meeting_id)
        return True

    async def add_audio(self, meeting_id: str, track: str, at_ms: int, pcm: bytes) -> None:
        """The next piece of one stream: 16 kHz mono PCM16, starting ``at_ms`` into the meeting."""
        rec = self.recording
        if rec is None or rec.id != meeting_id:
            raise MeetingError("This meeting is not being recorded.", 409)
        if track not in TRACKS:
            raise MeetingError("Unknown track.")
        if len(pcm) > MAX_CHUNK_BYTES:
            raise MeetingError("That is too much audio at once.", 413)
        rec.heard = time.monotonic()
        if len(pcm) < 2 or at_ms == rec.last_at[track]:  # sent again: the answer to the first time got lost
            return
        rec.last_at[track] = at_ms
        # The computer's sound can pause while nothing plays, so the client's clock counts; never back in time.
        at = max(rec.clock[track], int(at_ms))
        pcm = pcm[: len(pcm) - len(pcm) % 2]
        vad = rec.vads[track]
        if at - rec.clock[track] > 1500:  # a gap: what was being said ended there
            self._cut(rec, track)
        for i in range(0, len(pcm), SLICE_MS * BYTES_PER_MS):
            part = pcm[i : i + SLICE_MS * BYTES_PER_MS]
            end = at + (i + len(part)) // BYTES_PER_MS
            for event in vad.feed(part):
                if event.kind == "speech_start":
                    rec.speech_from[track] = max(0, end - PREROLL_MS)
                else:
                    self._queue(rec, track, event.pcm)
                    rec.speech_from[track] = end  # the longest piece was cut: the next one goes on from here
            rec.clock[track] = end
        if rec.waiting > MAX_WAITING_BYTES:
            await self.end(meeting_id, error="This computer couldn't write the meeting down fast enough, so recording stopped.")

    def _queue(self, rec: Recording, track: str, pcm: bytes) -> None:
        start = rec.speech_from[track]
        rec.waiting += len(pcm)
        rec.queue.put_nowait((track, start, start + len(pcm) // BYTES_PER_MS, pcm))

    def _cut(self, rec: Recording, track: str) -> None:
        """What is being said on this track ends here."""
        vad = rec.vads[track]
        event = vad.flush() if vad.in_speech else None
        if event is not None:
            self._queue(rec, track, event.pcm)
        vad.reset()

    async def _write_down(self, rec: Recording) -> None:
        """Speech to text, one piece at a time, in the order it was said."""
        while (piece := await rec.queue.get()) is not None:
            track, start, end, pcm = piece
            try:
                # dictation's recognizer: always on this computer, also when voice chats use a cloud service
                text = await self.app.voice.dictation_stt.transcribe(pcm, SAMPLE_RATE)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("meetings: %.1f s of speech not written down: %s", (end - start) / 1000, type(exc).__name__)
                why = str(exc) if isinstance(exc, VoiceError) else ""
                await self.app.store.execute(
                    "UPDATE meetings SET missed_ms = missed_ms + ?, error = COALESCE(error, ?) WHERE id=?",
                    (end - start, why or None, rec.id),
                )
            else:
                if text.strip():
                    await self.app.store.execute(
                        "INSERT INTO meeting_lines(meeting_id, track, at_ms, end_ms, text) VALUES(?,?,?,?,?)",
                        (rec.id, track, start, end, text.strip()),
                    )
            rec.waiting -= len(pcm)
            self._publish(rec.id)

    async def _check_recording(self) -> None:
        rec = self.recording
        if rec is None:
            return
        now = time.monotonic()
        if now - rec.heard > SILENT_CLIENT_S or now - rec.started > self.app.config.meetings.max_hours * 3600:
            await self.end(rec.id)

    async def end(self, meeting_id: str, *, error: str | None = None, missed_ms: int = 0) -> None:
        """Turn the microphone off, then write down the rest and the notes in the background. ``missed_ms``: sound the
        client recorded and could not deliver."""
        rec = self.recording
        if rec is None or rec.id != meeting_id:  # already ended: pressing Stop twice is not an error
            await self._add_missed(meeting_id, missed_ms)  # the last seconds, when it ended without the client
            return
        self.recording = None
        self.app.sensors.end(self._sensor(meeting_id))
        for track in TRACKS:
            self._cut(rec, track)
        rec.queue.put_nowait(None)
        # before the first await, so Stop everything and Remove find the worker whenever they come
        self._work(meeting_id, self._finish(rec), rec.worker)
        try:
            await self._set(meeting_id, status="transcribing", ended_at=now_iso(), **({"error": error} if error else {}))
            await self._add_missed(meeting_id, missed_ms)
        finally:  # the device turns its microphone off, whatever went wrong with saving; the rest is on its way by now
            rec.ended.set()
        await self._apply_visibility()

    async def _add_missed(self, meeting_id: str, ms: int) -> None:
        if ms > 0:
            await self.app.store.execute("UPDATE meetings SET missed_ms = missed_ms + ? WHERE id=?", (ms, meeting_id))
            self._publish(meeting_id)

    def _work(self, meeting_id: str, coro: Coroutine[Any, Any, None], worker: asyncio.Task | None = None) -> None:
        task = asyncio.create_task(coro, name=f"meetings:finish:{meeting_id}", context=detached("background", requested=True))
        self._finishing[meeting_id] = task

        def done(t: asyncio.Task) -> None:
            if self._finishing.get(meeting_id) is t:
                del self._finishing[meeting_id]
            if worker is not None:  # a task cancelled before its first step never runs its own clean-up
                worker.cancel()

        task.add_done_callback(done)

    async def _finish(self, rec: Recording) -> None:
        assert rec.worker is not None
        try:
            await rec.worker
        except asyncio.CancelledError:
            rec.worker.cancel()
            raise
        await self._write_notes(rec.id)

    async def _write_notes(self, meeting_id: str) -> None:
        lines, echoes = notes.drop_echoes(await self._lines(meeting_id))
        for line in echoes:
            await self.app.store.execute("DELETE FROM meeting_lines WHERE id=?", (line["id"],))
        row = await self._row(meeting_id)
        if row is None:
            return
        if not lines:
            missed = row["missed_ms"] > 0
            await self._set(meeting_id, status="stopped", error=(
                row["error"] or "The speech in this meeting couldn't be turned into text." if missed
                else "Nobody was heard in this recording."
            ))
            return
        await self._set(meeting_id, status="summarizing")
        try:
            found = await notes.write_notes(self.app.llm, lines, self.app.config.assistant.user_name, bool(row["others"]))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("meetings: no notes for %s: %s", meeting_id, type(exc).__name__)
            why = str(exc) if isinstance(exc, PlainProviderError) else (
                "The model's answer couldn't be used." if isinstance(exc, notes.UnusableAnswer) else "The model didn't answer.")
            await self._set(meeting_id, status="stopped", error=f"The notes couldn't be written. {why}")
            return
        async with self._making_task:  # a task made right now must not lose its link to these new notes
            row = await self._row(meeting_id)
            if row is None:  # deleted while the model wrote
                return
            # a task already made from an action item stays linked when the notes are written again
            before = json.loads(row["actions"])
            for same in (lambda new, old: new["what"] == old["what"], lambda new, old: notes.same_item(new["what"], old["what"])):
                for action in found["actions"]:
                    old = None if action["task_id"] else next(
                        (o for o in before if same(action, o) and o["who"] == action["who"] and o["due"] == action["due"]), None)
                    if old is not None:
                        action.update(id=old["id"], task_id=old["task_id"])
                        before.remove(old)
            title = row["title"] if row["named"] else found["title"]
            await self._set(
                meeting_id, status="ready", title=title, summary=found["summary"],
                decisions=json.dumps(found["decisions"]), actions=json.dumps(found["actions"]),
            )
        count = len(found["actions"])
        todo = f" {count} action item{'s' if count != 1 else ''} to look at." if count else ""
        await self.app.notify(
            "info", f"The notes of \"{title or 'your meeting'}\" are ready.{todo}", title="Meeting notes",
            payload={"meeting_id": meeting_id},
        )

    # ------------------------------------------------------------------ what there is
    async def _row(self, meeting_id: str) -> dict | None:
        row = await self.app.store.fetchone("SELECT * FROM meetings WHERE id=?", (meeting_id,))
        return dict(row) if row else None

    async def _lines(self, meeting_id: str) -> list[dict]:
        rows = await self.app.store.fetchall(
            "SELECT id, track, at_ms, end_ms, text FROM meeting_lines WHERE meeting_id=? ORDER BY at_ms, id", (meeting_id,))
        return [dict(r) for r in rows]

    @staticmethod
    def _public(row: dict) -> dict:
        end = datetime.fromisoformat(row["ended_at"]) if row["ended_at"] else None
        return {
            "id": row["id"], "title": row["title"], "status": row["status"], "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "minutes": round((end - datetime.fromisoformat(row["started_at"])).total_seconds() / 60) if end else None,
            "others": bool(row["others"]), "device": row["device"], "summary": row["summary"], "decisions": json.loads(row["decisions"]),
            "actions": json.loads(row["actions"]), "missed_seconds": round(row["missed_ms"] / 1000), "error": row["error"],
        }

    async def overview(self) -> list[dict]:
        rows = await self.app.store.fetchall("SELECT * FROM meetings ORDER BY started_at DESC")
        return [self._public(dict(r)) for r in rows]

    async def get(self, meeting_id: str) -> dict | None:
        row = await self._row(meeting_id)
        if row is None:
            return None
        lines = await self._lines(meeting_id)
        return {**self._public(row), "lines": [{k: ln[k] for k in ("track", "at_ms", "text")} for ln in lines]}

    async def rename(self, meeting_id: str, title: str) -> dict | None:
        title = " ".join(title.split())[:120]
        await self._set(meeting_id, title=title, named=int(bool(title)))
        return await self.get(meeting_id)

    async def write_again(self, meeting_id: str) -> dict | None:
        row = await self._row(meeting_id)
        if row is None:
            return None
        if row["status"] == "recording" or row["status"] in BUSY or meeting_id in self._finishing:
            raise MeetingError("The notes of this meeting are still being written.", 409)
        await self._set(meeting_id, status="summarizing", error=None)
        if meeting_id not in self._finishing:
            self._work(meeting_id, self._write_notes(meeting_id))
        return await self.get(meeting_id)

    async def remove(self, meeting_id: str) -> bool:
        if await self._row(meeting_id) is None:
            return False
        rec = self.recording
        if rec is not None and rec.id == meeting_id:
            self.recording = None
            rec.ended.set()
            self.app.sensors.end(self._sensor(meeting_id))
            if rec.worker is not None:
                await cancel_tasks({rec.worker})
        if (task := self._finishing.get(meeting_id)) is not None:
            await cancel_tasks({task})
        await self.app.store.execute("DELETE FROM meeting_lines WHERE meeting_id=?", (meeting_id,))
        await self.app.store.execute("DELETE FROM meetings WHERE id=?", (meeting_id,))
        await self._apply_visibility()
        self._publish(meeting_id, removed=True)
        return True

    async def make_task(self, meeting_id: str, action_id: str) -> dict:
        """A task from one action item, because the user pressed its button. The words were said by others, so it is
        planned like a task another app asked for: its plan always waits for the user, and the item counts as
        outside content in every run (sentient/tasks/mcp_tasks.py)."""
        async with self._making_task:
            row = await self._row(meeting_id)
            action = next((a for a in json.loads(row["actions"]) if a["id"] == action_id), None) if row else None
            if row is None or action is None:
                raise MeetingError("This action item is gone. The notes were written again.", 404)
            if action["task_id"]:
                raise MeetingError("There is already a task for this.", 409)
            prompt = action["what"] + (f" (due: {action['due']})" if action["due"] else "")
            task = await self.app.tasks.create_from_meeting(prompt, row["title"], meeting_id)
            await self._link(meeting_id, lambda a: a["id"] == action_id, task["task_id"])
            return task

    async def _link(self, meeting_id: str, which: Callable[[dict], bool], task_id: str | None) -> None:
        """Read again just before writing: the notes may have been written anew in the meantime."""
        row = await self._row(meeting_id)
        actions = json.loads(row["actions"]) if row else []
        if any(which(a) for a in actions):
            await self._set(meeting_id, actions=json.dumps([{**a, "task_id": task_id} if which(a) else a for a in actions]))

    async def _unlink_deleted_tasks(self) -> None:
        async with self.app.bus.subscribe() as queue:
            while True:
                event = await queue.get()
                if event["type"] == "task.deleted":
                    await self.forget_task(event["data"]["task_id"])

    async def forget_task(self, task_id: str) -> None:
        """The task is deleted: its action item can become a new one."""
        async with self._making_task:
            for row in await self.app.store.fetchall("SELECT id FROM meetings WHERE instr(actions, ?)", (task_id,)):
                await self._link(row["id"], lambda a: a["task_id"] == task_id, None)

    async def search(self, query: str, limit: int = 5) -> list[dict]:
        """Meetings that mention the words of ``query``, best first; the newest ones when it names nothing."""
        tokens = notes.search_terms(query)
        found = []
        for row in await self.app.store.fetchall("SELECT * FROM meetings WHERE status != 'recording' ORDER BY started_at DESC"):
            meeting = self._public(dict(row))
            lines = await self._lines(row["id"])
            text = " ".join([meeting["title"], meeting["summary"], *meeting["decisions"],
                             *(a["what"] for a in meeting["actions"]), *(ln["text"] for ln in lines)]).lower()
            hits = [t for t in tokens if t in text]
            if hits or not tokens:
                said = [ln for ln in lines if any(t in ln["text"].lower() for t in hits)]
                found.append((len(hits), {**meeting, "said": notes.as_text(said[:6], meeting["others"])}))
        found.sort(key=lambda x: -x[0])  # stable: newest first among equals
        return [m for _, m in found[:limit]]

    # ------------------------------------------------------------------ helpers
    async def _set(self, meeting_id: str, **fields: Any) -> None:
        names = ", ".join(f"{k}=?" for k in fields)
        await self.app.store.execute(f"UPDATE meetings SET {names} WHERE id=?", (*fields.values(), meeting_id))
        self._publish(meeting_id)

    def _publish(self, meeting_id: str, **extra: Any) -> None:
        rec = self.recording
        self.app.bus.publish("meetings.updated", {"id": meeting_id, "recording": rec.id if rec else None, **extra})
