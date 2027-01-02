"""Chat subagents: background and parallel workers spawned by the assistant (docs/API.md section 10).

A subagent is one ``Agent.run_loop`` with its own message list, a focused system
prompt, the ``subagents.role`` model (the chat's own model where that is the primary one, #312),
``subagents.max_rounds`` rounds and a timeout. It cannot talk to the user, so it cannot run anything that would need
an approval, anything of effective risk ``send``/``exec``, or start subagents:
those calls come back as refusals the model can relay.

- Foreground (``delegate_task``): the parent tool call waits; every step is
  streamed to the chat as ``tool_progress`` (kind ``subagent``).
- Background: the tool returns at once; when the subagent finishes, its summary
  is added to the chat as an assistant message and a notification is created.
- Reader (``read``, the ``read_with_reader`` tool, #144, ADR 0031): no loop and no tools at all. One model call
  reads an outside document and code keeps only the requested fields (``sentient.agent.reader``). Its row has
  ``kind = "reader"``, ``tool_calls = 0`` and a trace of the fields asked for and the fields returned.
- Coordinator (``coordinate``, the ``coordinate_goal`` tool, #109): a goal split into parts, one worker for each, and one
  answer from all their reports. Its row has ``kind = "coordinator"``, and ``parent_call_id`` of its workers is its id.

Every state change is persisted in the ``subagents`` table and published as
``subagent.updated``.

A worker's transcript is saved before and after every tool call, so a restart doesn't lose its work (#577): the user
can let it carry on (``carry_on``), and a task run that resumes finishes its own helpers first (``finish_for_run``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from sentient import paths
from sentient.agent import coordinator, reader
from sentient.agent.loop import (
    Budget,
    LoopResult,
    action_call_history,
    browser_click_history,
    history_to_openai,
)
from sentient.agent.patience import Patience
from sentient.llm import claude_code
from sentient.llm.events import Error, TextDelta, ToolCallEvent, ToolResultEvent
from sentient.llm.jobs import detached
from sentient.services import Service, cancel_tasks
from sentient.store.db import new_id, now_iso
from sentient.tools.base import MEMORY_TOOLS, Risk, Tool
from sentient.tools.rules import HELPERS_SOURCE

log = logging.getLogger(__name__)

MAX_EVENTS = 200
PLUGIN_ID = "subagents"
RESEARCH_TOOLS = ("web_search", "web_fetch")
INTERRUPTED_EVENT = "subagent_interrupted"
# read right before the reply: a small model otherwise answers the goal by itself, with made-up prices
WORKING_NOTE = ("Nothing is known yet. Say in one or two sentences what is being looked into and that the answer will be "
                "posted here. Give no plan, prices or suggestions now.")
# a helper going round in circles has usually found something, and a stop would lose it
REPORT_NOW = ("{name} keeps giving the same result, so don't call it like that again. Write your report now from what you "
              "have found, and say plainly what you could not find out.")
NO_REPORT = "It ended without saying what it found."
UpdateFn = Callable[[str, str], Any]  # (subagent_id, message)

SUBAGENT_SYSTEM = """You are a subagent of {assistant}, the personal assistant of {user}. The main assistant gave you one goal. \
Work on it on your own with your tools, then report back.

Rules:
- You cannot talk to {user} and nobody will answer questions. Make reasonable assumptions and say which.
- You cannot send, post, buy, delete or run code, and you cannot start other subagents. If the goal needs that, \
stop and say exactly what the main assistant should do.
- Never invent results. If a tool fails, try one sensible alternative, then report what failed.
- For long output, save a file with file_write when that tool is available and mention its name.
- Finish with a concise report for the main assistant: what you found or did, key facts with their sources, \
files created, and anything left open. No greetings.

Now: {now}"""

INTERRUPTED = "Sentient restarted before this helper finished."
RESUME_NOTE = (
    "Sentient was restarted while you were working. Everything above already happened. Do not repeat a step whose "
    "result is shown. Carry on from there, then give your final report."
)
UNKNOWN_OUTCOME = (
    "Sentient restarted while this was running, so it may or may not have happened. Check first, and only do it again "
    "if it did not happen."
)

_VERBS = {Risk.send: "send, delete or spend", Risk.exec: "run code or commands"}


class CannotCarryOn(Exception):
    """This helper has nothing to carry on from, or is already working."""


@dataclass
class _Job:
    """One worker: what it was asked, the limits of the turn that started it, and how far it got. Everything but the
    transcript and the events is saved as ``subagents.state``."""

    goal: str
    context: str = ""
    tools: list[str] | None = None  # as asked for; the tools it got once it has started
    session_id: str | None = None
    background: bool = False
    origin: str = "user"
    untrusted: str = ""
    memory_allowed: bool = True
    parts: list[str] = field(default_factory=list)  # a coordinator's: what each of its helpers does (#109)
    part_of: str = ""  # a helper's: the coordinator it works for, which picks it up again after a restart
    open_calls: list[str] = field(default_factory=list)  # calls that had started but not finished
    steps: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: int = 0
    files: list[str] = field(default_factory=list)
    files_marked: int = 0  # so many of them have marked the chat (#666)
    may_be_saving: bool = False  # a call that isn't a look-up has started and not finished
    messages: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    def state(self) -> str:
        kept = asdict(self)
        for column in ("goal", "context", "session_id", "background", "messages", "events"):  # columns of their own
            kept.pop(column)
        return json.dumps(kept, default=str)

    @classmethod
    def load(cls, row: Any) -> _Job:
        known = cls.__dataclass_fields__
        saved = {k: v for k, v in _loads(row["state"], {}).items() if k in known}
        return cls(**{
            **saved, "goal": row["goal"], "context": row["context"] or "", "session_id": row["session_id"],
            "background": bool(row["background"]), "messages": _loads(row["messages"], []),
            "events": _loads(row["events"], []),
        })


def _loads(value: Any, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _row(r: Any, *, events: bool = True) -> dict:
    d = dict(r)
    out = {
        "subagent_id": d["id"],
        "session_id": d.get("session_id"),
        "parent_call_id": d.get("parent_call_id"),
        "goal": d["goal"],
        "kind": d.get("kind") or "worker",
        "status": d["status"],
        "background": bool(d.get("background")),
        "summary": d.get("summary"),
        "error": d.get("error"),
        "tool_calls": int(d.get("tool_calls") or 0),
        "files_created": _loads(d.get("files_created"), []),
        "started_at": d.get("started_at"),
        "finished_at": d.get("finished_at"),
        # a task run's helper carries on with its run, and a coordinator's with the coordinator, not by hand (#577)
        "can_resume": d["status"] == "error" and bool(d.get("state")) and not d.get("run_id")
        and not _loads(d["state"], {}).get("part_of"),
    }
    if events:
        out["events"] = _loads(d.get("events"), [])
    return out


def _files_from(result: Any) -> list[str]:
    """The files one of the subagent's own tool calls saved, relative to the files folder: any result whose ``path``
    is inside the files folder, a script run's ``files_created``, and the browser's screenshot (``file``) and
    ``downloads``, which are relative names and count only when the file is there (#497). Read from its results rather
    than by comparing the folder before and after, so helpers running at once never report each other's files (#94)."""
    if not isinstance(result, dict):
        return []
    names: list[str] = []
    root = paths.files_dir().resolve()
    path = result.get("path")
    if isinstance(path, str) and Path(path).is_absolute():
        with contextlib.suppress(OSError, ValueError):
            names.append(Path(path).resolve().relative_to(root).as_posix())
    downloads = result.get("downloads")
    for name in [result.get("file"), *(downloads if isinstance(downloads, list) else [])]:
        if isinstance(name, str) and name and not Path(name).is_absolute():
            with contextlib.suppress(OSError, ValueError):
                saved = (root / name).resolve()
                if saved.is_file():
                    names.append(saved.relative_to(root).as_posix())
    names += [n for n in result.get("files_created") or [] if isinstance(n, str)]
    return names


def _short(value: Any, limit: int = 1000) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


class SubagentManager(Service):
    name = "subagents"

    def __init__(self, app: Any):
        super().__init__(app)
        self._tasks: dict[str, asyncio.Task] = {}
        self._picking_up = asyncio.Lock()  # an interrupted helper is marked as working and gets its task in one go
        self._active = 0
        self._slot_free: asyncio.Condition | None = None
        self.closing = False  # Sentient is closing: a helper cut off now stays 'running' and is picked up at the start

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        self.closing = False
        store = self.app.store
        cut_off = await store.fetchall("SELECT * FROM subagents WHERE status = 'running' ORDER BY started_at, rowid")
        await store.execute(
            "UPDATE subagents SET status = 'error', error = ?, finished_at = ? WHERE status = 'running'",
            (INTERRUPTED, now_iso()),
        )
        # a helper of a run that isn't resuming has nobody to report to
        await store.execute(
            "UPDATE subagents SET messages = NULL, state = NULL WHERE run_id IS NOT NULL AND state IS NOT NULL"
            " AND run_id NOT IN (SELECT id FROM task_runs WHERE status IN ('processing', 'waiting_for_user'))"
        )
        await store.execute(  # nor has a helper whose coordinator has ended
            "UPDATE subagents SET messages = NULL, state = NULL WHERE state IS NOT NULL AND parent_call_id IN"
            " (SELECT id FROM subagents WHERE kind = 'coordinator' AND state IS NULL)"
        )
        self.app.registry.set_hidden(PLUGIN_ID, not self.app.config.subagents.enabled)
        for row in cut_off:
            await self._offer_to_carry_on(row)

    async def _offer_to_carry_on(self, row: Any) -> None:
        session_id = row["session_id"]
        if not session_id or not row["state"] or row["run_id"] or _loads(row["state"], {}).get("part_of"):
            return
        session = await self.app.store.get_session(session_id)
        if session is None or session["incognito"]:  # an incognito chat is about to be deleted (#154)
            return
        goal = _short(row["goal"], 120)
        with contextlib.suppress(Exception):
            await self.app.notify(
                "info", f"Sentient restarted while a helper was working on: {goal}\n\nIt can carry on where it stopped.",
                title="A helper was interrupted",
                payload={"event": INTERRUPTED_EVENT, "subagent_id": row["id"], "session_id": session_id, "goal": goal},
            )

    async def stop(self) -> None:
        self.closing = True
        tasks = list(self._tasks.values())
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await super().stop()

    async def halt(self) -> int:
        """Stop everything: cancel every running helper (they end as ``cancelled``)."""
        return await cancel_tasks(self._tasks.values(), timeout=10)

    # ------------------------------------------------------------------ queries
    async def get(self, subagent_id: str, *, events: bool = True) -> dict | None:
        r = await self.app.store.fetchone("SELECT * FROM subagents WHERE id = ?", (subagent_id,))
        return _row(r, events=events) if r else None

    async def list_for_session(self, session_id: str, limit: int = 100) -> list[dict]:
        rows = await self.app.store.fetchall(
            "SELECT * FROM subagents WHERE session_id = ? ORDER BY started_at DESC, rowid DESC LIMIT ?",
            (session_id, limit),
        )
        return [_row(r) for r in rows]

    def is_running(self, subagent_id: str) -> bool:
        t = self._tasks.get(subagent_id)
        return bool(t and not t.done())

    # ------------------------------------------------------------------ actions
    async def cancel_for_session(self, session_id: str, *, since: str = "") -> int:
        """Cancel the helpers a chat started (before the chat is deleted), or only those started from ``since`` on (it
        is rewound to there). Returns how many were running."""
        rows = await self.app.store.fetchall(
            "SELECT id FROM subagents WHERE session_id = ? AND status = 'running' AND started_at >= ?", (session_id, since)
        )
        tasks = [t for r in rows if (t := self._tasks.get(r["id"])) is not None and not t.done()]
        return await cancel_tasks(tasks, timeout=10) if tasks else 0

    async def cancel(self, subagent_id: str) -> dict | None:
        task = self._tasks.get(subagent_id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait({task}, timeout=10)
        elif subagent_id not in self._tasks:  # still listed: it is saving its own result right now
            async with self._picking_up:
                started = subagent_id in self._tasks  # it was just being picked up again: there is a task to stop now
                sub = None if started else await self.get(subagent_id, events=False)
                if sub and sub["status"] == "running":  # orphaned row: nothing is running it any more
                    await self._update(subagent_id, status="cancelled", finished_at=now_iso(), messages=None, state=None)
                    self._publish(await self.get(subagent_id, events=False))
            if started:
                return await self.cancel(subagent_id)
        return await self.get(subagent_id)

    async def delegate(
        self,
        goal: str,
        *,
        context: str = "",
        tools: list[str] | None = None,
        session_id: str | None = None,
        parent_call_id: str | None = None,
        background: bool = False,
        on_update: UpdateFn | None = None,
        origin: str = "user",
        untrusted: str = "",
        memory_allowed: bool = True,
        run_id: str | None = None,
        part_of: str = "",
    ) -> dict:
        """Start a subagent. Foreground: waits and returns ``{subagent_id, status, summary, files_created}``
        (plus ``error``). Background: returns ``{subagent_id, status: "running"}`` right away. ``origin`` is the
        parent run's ``ToolContext.origin``: a subagent of work nobody asked for may only read too (ADR 0017).
        ``untrusted`` is the parent's ``ToolContext.untrusted``: outside content it read still counts (ADR 0018).
        ``memory_allowed`` is the parent's ``ToolContext.memory_allowed`` (#525): False, the helper gets no memory
        tools, no user name and nothing Sentient knows, like the turn that started it. ``run_id`` is the task run it
        works for, which picks it up again after a restart (#577)."""
        cfg = self.app.config.subagents
        if not cfg.enabled:
            return {"status": "error", "error": "Subagents are turned off in Settings."}
        goal = (goal or "").strip()
        if not goal:
            return {"status": "error", "error": "A subagent needs a goal."}
        if self.app.agent is None:
            return {"status": "error", "error": "The assistant is not ready yet."}
        sub_id = new_id()
        job = _Job(
            goal=goal, context=context or "", tools=tools or None, session_id=session_id, background=bool(background),
            origin=origin, untrusted=untrusted, memory_allowed=memory_allowed, part_of=part_of,
        )
        return await self._launch(sub_id, job, parent_call_id=parent_call_id, run_id=run_id, on_update=on_update)

    async def _launch(
        self, sub_id: str, job: _Job, *, parent_call_id: str | None, run_id: str | None, on_update: UpdateFn | None
    ) -> dict:
        await self.app.store.execute(
            "INSERT INTO subagents(id, session_id, parent_call_id, goal, kind, context, tools, status, background, events,"
            " started_at, run_id, state) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                sub_id, job.session_id, parent_call_id, job.goal, "coordinator" if job.parts else "worker",
                job.context or None, json.dumps(job.tools) if job.tools else None,
                "running", int(job.background), "[]", now_iso(), run_id, job.state(),
            ),
        )
        self._publish(await self.get(sub_id, events=False))
        task = self._start_task(sub_id, job, on_update)
        if job.background:
            return {"subagent_id": sub_id, "status": "running"}
        await task  # cancelling the parent tool call cancels the subagent too
        return await self._outcome(sub_id)

    async def coordinate(
        self,
        goal: str,
        *,
        context: str = "",
        session_id: str | None = None,
        parent_call_id: str | None = None,
        background: bool = False,
        on_update: UpdateFn | None = None,
        origin: str = "user",
        untrusted: str = "",
        memory_allowed: bool = True,
        run_id: str | None = None,
    ) -> dict:
        """Split ``goal`` into parts, have a helper work on each at the same time, and make one answer of their reports
        (#109). Like ``delegate``, plus ``parts``: what each helper does. The splitting is done before this returns,
        so the user hears it. A goal that is only one piece of work gets one ordinary helper."""
        limits = {"origin": origin, "untrusted": untrusted, "memory_allowed": memory_allowed}
        goal = coordinator.without_tool_names(goal or "")
        parts: list[str] = []
        if goal and self.app.config.subagents.enabled and self.app.agent is not None:
            with claude_code.private(not memory_allowed):  # no account email (#533)
                parts = await coordinator.split(self.app.llm, goal, context)
        if len(parts) < 2:  # also when helpers are off or there is no goal: it says so
            return await self.delegate(goal, context=context, session_id=session_id, parent_call_id=parent_call_id,
                                       background=background, on_update=on_update, run_id=run_id, **limits)
        job = _Job(goal=goal, context=context or "", session_id=session_id, background=bool(background), parts=parts, **limits)
        out = await self._launch(new_id(), job, parent_call_id=parent_call_id, run_id=run_id, on_update=on_update)
        note = {"note": WORKING_NOTE} if out.get("status") == "running" else {}
        return {**out, "parts": parts, **note}

    def _start_task(self, sub_id: str, job: _Job, on_update: UpdateFn | None) -> asyncio.Task:
        task = asyncio.create_task(
            (self._run_coordinator if job.parts else self._run)(sub_id, job, on_update),
            name=f"subagent:{sub_id}",
            # a foreground helper is part of whatever waits on it (a chat reply); a background one is task work (#149)
            context=detached("task") if job.background else None,
        )
        self._tasks[sub_id] = task
        task.add_done_callback(lambda _t, sid=sub_id: self._tasks.pop(sid, None))
        return task

    async def _outcome(self, sub_id: str) -> dict:
        """What the ``delegate_task`` call that waited on this helper returns."""
        sub = await self.get(sub_id, events=False) or {}
        out = {
            "subagent_id": sub_id,
            "status": sub.get("status"),
            "summary": sub.get("summary") or "",
            "files_created": sub.get("files_created") or [],
        }
        if sub.get("error"):
            out["error"] = sub["error"]
        return out

    async def read(
        self,
        document: str,
        fields: list[reader.Field],
        *,
        source: str,
        session_id: str | None = None,
        parent_call_id: str | None = None,
        attended: bool = False,
    ) -> dict:
        """The reader (#144): one tool-free model call reads ``document`` (outside content from ``source``) and only
        the requested ``fields`` come back, checked in code. Recorded as a ``kind = "reader"`` subagent whose trace
        shows the fields asked for and returned, and no tool calls. Returns ``{subagent_id, status, fields}`` or
        ``{subagent_id, status: "error", error}``."""
        sub_id = new_id()
        names = ", ".join(f.name for f in fields)
        goal = f"Read {source} for: {names}"[:500]
        events: list[dict] = [{"timestamp": now_iso(), "message": {
            "type": "info", "content": "Reader started with no tools. Fields asked for: "
            + ", ".join(f"{f.name} ({f.describe()})" for f in fields)}}]
        await self.app.store.execute(
            "INSERT INTO subagents(id, session_id, parent_call_id, goal, kind, tools, status, background, events,"
            " started_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (sub_id, session_id, parent_call_id, goal, "reader", "[]", "running", 0, json.dumps(events), now_iso()),
        )
        self._publish(await self.get(sub_id, events=False))
        status, error, values = "completed", None, None
        # its own task, so ``cancel(sub_id)`` (POST /api/subagents/{id}/cancel) stops the model call too
        task = asyncio.create_task(reader.read(self.app.llm, document, fields, source=source, attended=attended),
                                   name=f"reader:{sub_id}")
        self._tasks[sub_id] = task
        try:
            values = await task
            events.append({"timestamp": now_iso(), "message": {
                "type": "final_answer", "content": json.dumps(values, ensure_ascii=False)}})
        except asyncio.CancelledError:
            status, error = "cancelled", "The reader was stopped."
            if not task.cancelled() or (asyncio.current_task() and asyncio.current_task().cancelling()):
                task.cancel()
                raise  # the parent was stopped: pass it on
            events.append({"timestamp": now_iso(), "message": {"type": "info", "content": "Cancelled."}})
        except reader.ReaderError as exc:
            status, error = "error", str(exc)
            events.append({"timestamp": now_iso(), "message": {"type": "error", "content": error}})
        finally:
            self._tasks.pop(sub_id, None)
            await asyncio.shield(self._update(
                sub_id, status=status, error=error, tool_calls=0, finished_at=now_iso(),
                summary=json.dumps(values, ensure_ascii=False) if values is not None else None,
                events=json.dumps(events, default=str),
            ))
            self._publish(await self.get(sub_id, events=False))
        if values is None:
            return {"subagent_id": sub_id, "status": status if status == "cancelled" else "error",
                    "error": error or "The reader failed."}
        return {"subagent_id": sub_id, "status": "completed", "fields": values}

    async def delegate_many(
        self,
        tasks: list[dict],
        *,
        session_id: str | None = None,
        parent_call_id: str | None = None,
        on_update: UpdateFn | None = None,
        origin: str = "user",
        untrusted: str = "",
        memory_allowed: bool = True,
        run_id: str | None = None,
    ) -> list[dict]:
        """Run several foreground subagents; at most ``subagents.max_concurrent`` at a time. ``origin``,
        ``untrusted``, ``memory_allowed`` and ``run_id`` are the parent's, as for ``delegate``."""
        jobs = [
            self.delegate(
                str(t.get("goal") or ""),
                context=str(t.get("context") or ""),
                tools=t.get("tools") if isinstance(t.get("tools"), list) else None,
                session_id=session_id,
                parent_call_id=parent_call_id,
                on_update=on_update,
                origin=origin,
                untrusted=untrusted,
                memory_allowed=memory_allowed,
                run_id=run_id,
            )
            for t in tasks
        ]
        return list(await asyncio.gather(*jobs))

    # ------------------------------------------------------------------ internals
    def _publish(self, sub: dict | None) -> None:
        if sub is not None:
            sub = {k: v for k, v in sub.items() if k != "events"}
            self.app.bus.publish("subagent.updated", sub)

    async def _update(self, subagent_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        await self.app.store.execute(f"UPDATE subagents SET {cols} WHERE id = ?", (*fields.values(), subagent_id))

    @contextlib.asynccontextmanager
    async def _slot(self):
        if self._slot_free is None:
            self._slot_free = asyncio.Condition()
        async with self._slot_free:
            await self._slot_free.wait_for(lambda: self._active < self.app.config.subagents.max_concurrent)
            self._active += 1
        try:
            yield
        finally:
            async with self._slot_free:
                self._active -= 1
                self._slot_free.notify_all()

    def policy(self, session_id: str | None) -> Callable[[Tool, Risk, dict], str | None]:
        approvals = self.app.approvals

        def check(tool: Tool, risk: Risk, arguments: dict) -> str | None:
            if tool.plugin == PLUGIN_ID or tool.name.startswith("delegate_"):  # coordinate_goal is of the same plugin
                return "Subagents cannot start other subagents. Do this part yourself or report it back."
            if risk >= Risk.send:
                return (
                    f"A subagent cannot run '{tool.name}' because it can {_VERBS.get(risk, 'make changes')} "
                    f"(risk {risk.name}). Stop and tell the main assistant exactly what to run so it can ask the user."
                )
            if approvals.needs_approval(tool, session_id, risk):
                return (
                    f"'{tool.name}' needs the user's approval, which a subagent cannot ask for. "
                    "Stop and tell the main assistant exactly what to run."
                )
            return None

        return check

    def _usable_tools(self, *, memory_allowed: bool, part: bool = False) -> list[Tool]:
        """``part``: for a coordinator's helper. It can't turn its part into a Sentient task: a small model did that and
        reported it as done, so nobody did the work (#109)."""
        return [
            t for t in self.app.registry.tools()
            if t.plugin != PLUGIN_ID and not (t.risk >= Risk.send and t.risk_fn is None)
            and not (part and t.plugin == "tasks" and t.risk > Risk.read)
            and (memory_allowed or t.name not in MEMORY_TOOLS)
        ]

    async def _tool_names(
        self, goal: str, context: str, tools: list[str] | None, role: str, model: str | None = None,
        *, memory_allowed: bool = True, part: bool = False,
    ) -> list[str]:
        """The helper's tools: never wider than its parent turn's, so without memory (#525) no memory tools, even
        when the goal names them."""
        usable = self._usable_tools(memory_allowed=memory_allowed, part=part)
        usable_names = {t.name for t in usable}
        if tools:
            wanted: list[str] = []
            for n in tools:
                if n in usable_names:
                    wanted.append(n)
                else:  # a plugin id expands to its tools
                    wanted.extend(t.name for t in usable if t.plugin == n)
            if wanted:
                return list(dict.fromkeys(wanted))
        try:
            selected = await self.app.agent.tool_selector.select(
                f"{goal}\n{context}".strip(), model=model or self.app.llm.model_for(role)
            )
        except Exception as exc:
            log.debug("subagent tool selection failed: %s", exc)
            selected = None
        if selected is None:
            return [t.name for t in usable]
        if part:  # most parts are something to find out, and a small model is offered few tools
            selected = [*selected, *(n for n in RESEARCH_TOOLS if n not in selected)]
        return [n for n in selected if n in usable_names]

    def _system_prompt(self, *, private: bool = False) -> str:
        """``private``: started from a turn without memory (an incognito chat that doesn't use it, #154, #525), so the
        user's name stays out."""
        from sentient.tools.builtin.time_tool import resolve_tz

        cfg = self.app.config.assistant
        now = datetime.now(resolve_tz(cfg.timezone))
        return SUBAGENT_SYSTEM.format(
            assistant=cfg.name or "Sentient",
            user=(None if private else cfg.user_name) or "the user",
            now=f"{now.strftime('%A %Y-%m-%d %H:%M')} ({now.tzinfo})",
        )

    async def _save(self, sub_id: str, job: _Job, ctx: Any, result: LoopResult, budget: Budget, before: int,
                    calling: str = "") -> None:
        """Save how far a worker got, so a restart loses nothing it finished (#577). ``calling``: the tool about to run."""
        job.untrusted = ctx.untrusted
        if job.untrusted and job.session_id:
            # the chat can read its files before its report arrives (#666), also one whose helper is stopped while saving
            tool = self.app.registry.get(calling) if calling else None
            writes = bool(calling) and (tool is None or tool.risk > Risk.read)
            job.may_be_saving = writes or (job.may_be_saving and bool(job.open_calls))
            if (writes or len(job.files) > job.files_marked) and await self._nobody_waits(job):
                await self.app.agent.mark_helper_read(job.session_id)
                job.files_marked = len(job.files)
        job.steps, job.tokens, job.cost_usd = budget.steps, budget.tokens, budget.cost_usd
        job.tool_calls = before + result.tool_calls
        await self._update(
            sub_id, messages=json.dumps(job.messages, ensure_ascii=False, default=str), state=job.state(),
            events=json.dumps(job.events, default=str), tool_calls=job.tool_calls,
        )

    async def _nobody_waits(self, job: _Job) -> bool:
        """Whether this helper, or the coordinator it works for, runs in the background: no reply gets its result."""
        if job.background or not job.part_of:
            return job.background
        row = await self.app.store.fetchone("SELECT background FROM subagents WHERE id = ?", (job.part_of,))
        return bool(row and row["background"])

    def _carry_on_messages(self, job: _Job) -> list[dict]:
        """The saved transcript, ready to continue. A look-up that was cut off is simply made again; anything else that
        was running may have happened, and the helper is told so instead of repeating it blindly."""
        agent = self.app.agent
        messages = list(job.messages)
        answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
        calls = [c for m in messages if m.get("role") == "assistant" for c in m.get("tool_calls") or []]
        for call in calls:
            name = (call.get("function") or {}).get("name") or ""
            tool = self.app.registry.get(name)
            looks_up = tool is not None and tool.risk == Risk.read and tool.risk_fn is None
            if call.get("id") in job.open_calls and call.get("id") not in answered and not looks_up:
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": name,
                                 "content": json.dumps({"error": UNKNOWN_OUTCOME})})
        job.open_calls = []
        return [*agent.mark_outside_messages(history_to_openai(messages)), {"role": "user", "content": RESUME_NOTE}]

    async def _run(self, sub_id: str, job: _Job, on_update: UpdateFn | None) -> None:
        cfg = self.app.config.subagents
        agent = self.app.agent
        events = job.events
        result = LoopResult()
        before = job.tool_calls
        status, error = "completed", None
        ctx = None
        out_of_steps = f"Stopped after {cfg.max_rounds} steps without finishing."
        if job.messages and job.steps >= cfg.max_rounds:  # cut off in its last step
            await asyncio.shield(self._finish(sub_id, job, "error", out_of_steps, result))
            return

        def note(message: dict, text: str | None = None) -> None:
            events.append({"timestamp": now_iso(), "message": message})
            del events[:-MAX_EVENTS]
            if text and on_update is not None:
                try:
                    on_update(sub_id, text)
                except Exception as exc:
                    log.debug("subagent update listener failed: %s", exc)

        try:
            async with self._slot():
                resumed = bool(job.messages)
                started = "Carrying on after a restart" if resumed else "Started"
                note({"type": "info", "content": f"{started}: {job.goal[:200]}"}, started)
                incognito = await self.app.store.is_incognito(job.session_id)  # kept if the chat is deleted (#154)
                # never wider than the parent turn (#525); the chat's own setting still holds for a caller that
                # didn't pass the parent's decision
                allowed = job.memory_allowed and not (incognito and not self.app.config.chat.incognito_uses_memory)
                ctx = agent.tool_context(job.session_id, "subagent", origin=job.origin)
                ctx.incognito = incognito
                ctx.memory_allowed = allowed
                ctx.untrusted = job.untrusted
                ctx.extra["subagent_id"] = sub_id
                # where it would use the primary model, a helper uses the chat's own model (#312)
                model = await agent.helper_model(job.session_id, cfg.role)
                if resumed:  # the tools it had, as far as they are still there: never others in their place
                    usable = {t.name for t in self._usable_tools(memory_allowed=allowed, part=bool(job.part_of))}
                    names = [n for n in job.tools or [] if n in usable]
                else:
                    names = await self._tool_names(
                        job.goal, job.context, job.tools, cfg.role, model, memory_allowed=allowed,
                        part=bool(job.part_of))
                if resumed:
                    job.messages = self._carry_on_messages(job)
                    result.action_call_history.extend(action_call_history(job.messages, self.app.registry))
                    result.browser_click_history.extend(browser_click_history(job.messages))
                else:
                    job.messages = [
                        {"role": "system", "content": self._system_prompt(private=not allowed)},
                        {"role": "user", "content": f"Goal: {job.goal}"
                         + (f"\n\nContext:\n{job.context}" if job.context else "")},
                    ]
                job.tools = names
                budget = Budget(max_tokens=cfg.max_tokens, max_cost_usd=cfg.max_cost_usd,
                                tokens=job.tokens, cost_usd=job.cost_usd, steps=job.steps)
                narration = ""

                async def waited(seconds: float) -> None:
                    nonlocal narration
                    narration = ""  # what was cut off is written again
                    if (at := clock.when()) is not None:
                        clock.reschedule(at + seconds)

                async def tell(text: str) -> None:
                    note({"type": "info", "content": text}, text)
                    await self._save(sub_id, job, ctx, result, budget, before)

                # nobody waits for a background helper, so it can wait for the internet or its model (#669). A reply or
                # a run that waits for one hears that it failed, and the run then waits by itself
                hours = self.app.config.tasks.wait_for_model_hours if job.background else 0
                async with asyncio.timeout(cfg.timeout_minutes * 60) as clock:
                    async for event in agent.run_loop(
                        job.messages, ctx, result=result, role=cfg.role, model=model, tool_names=names,
                        max_rounds=cfg.max_rounds - job.steps,
                        use_approvals=False, policy=self.policy(job.session_id), source="subagent",
                        budget=budget, repeat_hint=REPORT_NOW, patience=Patience(hours * 3600.0, tell, waited),
                    ):
                        if isinstance(event, TextDelta):
                            narration += event.text
                        elif isinstance(event, ToolCallEvent):
                            if narration.strip():
                                note({"type": "thought", "content": narration.strip()[:1000]})
                            narration = ""
                            note(
                                {"type": "tool_call", "tool_name": event.name, "parameters": event.arguments},
                                f"Using {event.name}",
                            )
                            job.open_calls.append(event.call_id)  # saved before it runs: it may have happened (#577)
                            await self._save(sub_id, job, ctx, result, budget, before, calling=event.name)
                        elif isinstance(event, ToolResultEvent):
                            if not event.is_error:
                                job.files.extend(_files_from(event.result))
                            note(
                                {"type": "tool_result", "tool_name": event.name, "result": _short(event.result),
                                 "is_error": event.is_error},
                                f"{event.name} failed" if event.is_error else f"{event.name} finished",
                            )
                            job.open_calls = [c for c in job.open_calls if c != event.call_id]
                            await self._save(sub_id, job, ctx, result, budget, before)
                        elif isinstance(event, Error):
                            note({"type": "error", "content": event.message})
            if result.error:
                status, error = "error", result.error
            elif result.hit_step_limit:
                status, error = "error", out_of_steps
            elif not result.text.strip() and not job.files:  # asked for its report and still silent: not a result
                status, error = "error", NO_REPORT
        except TimeoutError:
            status, error = "error", f"Stopped after {cfg.timeout_minutes} minutes without finishing."
        except asyncio.CancelledError:
            if self.closing:  # it stays 'running', as after a crash: the next start offers to carry on (#577)
                raise
            job.tool_calls = before + result.tool_calls
            await asyncio.shield(self._finish(sub_id, job, "cancelled", None, result))
            raise
        except Exception as exc:
            log.exception("subagent %s failed", sub_id)
            status, error = "error", f"{type(exc).__name__}: {exc}"
        job.tool_calls = before + result.tool_calls
        if ctx is not None:  # also what it read just before it was stopped
            job.untrusted = ctx.untrusted or job.untrusted
        await self._finish(sub_id, job, status, error, result)

    async def _run_coordinator(self, sub_id: str, job: _Job, on_update: UpdateFn | None) -> None:
        """Every part that has no result yet, all at once (``subagents.max_concurrent`` at a time), then one answer.
        It takes no slot itself, or its own helpers might wait for it for ever."""
        status, error, result = "completed", None, LoopResult()

        async def note(text: str) -> None:
            job.events.append({"timestamp": now_iso(), "message": {"type": "info", "content": text}})
            await self._update(sub_id, events=json.dumps(job.events[-MAX_EVENTS:], default=str))
            if on_update is not None:
                with contextlib.suppress(Exception):
                    on_update(sub_id, text)

        async def work(part: str, row: Any) -> None:
            try:
                if row is None:
                    await self.delegate(
                        part, context=coordinator.part_context(job.goal, job.context, job.parts, part),
                        session_id=job.session_id, parent_call_id=sub_id, part_of=sub_id, on_update=on_update,
                        origin=job.origin, untrusted=job.untrusted, memory_allowed=job.memory_allowed,
                    )
                elif task := await self._pick_up(row["id"], background=False, on_update=on_update):
                    await task  # cut off by a restart; None for one that has ended
            except asyncio.CancelledError:
                me = asyncio.current_task()
                if me is None or me.cancelling():  # all of it was stopped, not only this helper
                    raise

        async def helpers() -> dict[str, Any]:
            rows = await self.app.store.fetchall("SELECT * FROM subagents WHERE parent_call_id = ? ORDER BY rowid", (sub_id,))
            job.tool_calls = sum(r["tool_calls"] or 0 for r in rows)
            job.files = [f for r in rows for f in _loads(r["files_created"], [])]
            return {r["goal"]: r for r in rows}

        async def stopped() -> None:
            await asyncio.gather(*working, return_exceptions=True)  # each saves what it did first
            for row in (await helpers()).values():
                if row["status"] == "running" and row["id"] not in self._tasks:  # saved, and stopped before it started
                    await self.cancel(row["id"])
            await self._finish(sub_id, job, "cancelled", None, result)

        working: list[asyncio.Task] = []
        try:
            await note(f"Working on {len(job.parts)} parts at the same time")
            before = await helpers()
            working = [asyncio.create_task(work(part, before.get(part))) for part in job.parts]
            await asyncio.gather(*working)
            rows = await helpers()
            # what a helper read counts for the answer made of it; one that can't say counts as having read something
            job.untrusted = job.untrusted or next(
                (r["untrusted"] or HELPERS_SOURCE for r in rows.values() if r["untrusted"] != ""), "")
            results = [
                {"goal": p, "status": rows[p]["status"], "summary": rows[p]["summary"], "error": rows[p]["error"],
                 "files": _loads(rows[p]["files_created"], [])}
                if p in rows else {"goal": p, "status": "error", "summary": "", "error": "It could not be started."}
                for p in job.parts
            ]
            if any(r["status"] == "completed" for r in results):
                await note("Putting the results together")
                with claude_code.private(not job.memory_allowed):
                    result.text = await coordinator.combine(self.app.llm, job.goal, job.context, results)
            else:
                status, error = "error", "None of the parts could be finished."
                result.text = coordinator.as_list(results)
        except asyncio.CancelledError:
            if self.closing:  # it stays 'running', like its helpers: the next start offers to carry on (#577)
                raise
            await asyncio.shield(stopped())
            raise
        except Exception as exc:
            log.exception("coordinator %s failed", sub_id)
            status, error = "error", f"{type(exc).__name__}: {exc}"
        await self._finish(sub_id, job, status, error, result)

    async def _finish(self, sub_id: str, job: _Job, status: str, error: str | None, result: LoopResult) -> None:
        summary = (result.text or "").strip()
        if result.hit_step_limit and summary.startswith("I reached the step limit"):
            summary = ""
        events, files = job.events, sorted(set(job.files))
        if job.may_be_saving and job.session_id and await self._nobody_waits(job):
            # stopped in the middle of a call: its file may be there, and the chat may have been trusted since it began
            await self.app.agent.mark_helper_read(job.session_id)
        if status == "completed":
            events.append({"timestamp": now_iso(), "message": {"type": "final_answer", "content": summary}})
        elif status == "error":
            events.append({"timestamp": now_iso(), "message": {"type": "error", "content": error or "failed"}})
        else:
            events.append({"timestamp": now_iso(), "message": {"type": "info", "content": "Cancelled."}})
        try:
            await self._update(
                sub_id,
                status=status,
                summary=summary or None,
                error=error,
                tool_calls=job.tool_calls,
                files_created=json.dumps(files),
                events=json.dumps(events[-MAX_EVENTS:], default=str),
                finished_at=now_iso(),
                untrusted=job.untrusted,
                messages=None,  # finished: nothing to carry on
                state=None,
            )
            sub = await self.get(sub_id, events=False)
            self._publish(sub)
            if job.background and job.session_id and status != "cancelled":
                await self._report_to_chat(sub_id, job.goal, job.session_id, status, summary, error, files,
                                           untrusted=job.untrusted)
        except Exception:
            log.exception("could not record the end of subagent %s", sub_id)

    # ------------------------------------------------------------------ after a restart (#577)
    async def _pick_up(self, subagent_id: str, *, background: bool, on_update: UpdateFn | None = None) -> asyncio.Task | None:
        """Start an interrupted helper again, or None when there is nothing to carry on (or someone else just did).
        Marking it and starting its task are one step to ``cancel``, so stopping it in between really stops it."""
        async with self._picking_up:
            row = await self.app.store.fetchone("SELECT * FROM subagents WHERE id = ?", (subagent_id,))
            cur = await self.app.store.execute(
                "UPDATE subagents SET status = 'running', error = NULL, finished_at = NULL, background = ?"
                " WHERE id = ? AND status = 'error' AND state IS NOT NULL", (int(background), subagent_id),
            )
            if not cur.rowcount:
                return None
            job = _Job.load(row)
            job.background = background
            task = self._start_task(subagent_id, job, on_update)
        self._publish(await self.get(subagent_id, events=False))
        return task

    async def carry_on(self, subagent_id: str) -> dict | None:
        """The user lets a helper cut off by a restart finish. The reply that waited for it is gone, so it works in the
        background and its result is added to the chat. Raises ``CannotCarryOn``; None when there is no such helper."""
        sub = await self.get(subagent_id, events=False)
        if sub is None:
            return None
        if not self.app.config.subagents.enabled:
            raise CannotCarryOn("Helpers are turned off in Settings.")
        if self.app.agent is None:
            raise CannotCarryOn("The assistant is not ready yet.")
        if not sub["can_resume"] or await self._pick_up(subagent_id, background=True) is None:
            raise CannotCarryOn("This helper has nothing to carry on.")
        return await self.get(subagent_id)

    async def finish_for_run(
        self, run_id: str, on_update: UpdateFn | None = None, *, checkpoint: list[dict] | None = None
    ) -> list[dict]:
        """A task run is resuming: finish the helpers it was waiting on, and return the calls and results its
        transcript (``checkpoint``) doesn't have yet, so the run reads their work instead of starting them again: also of
        helpers that had ended when Sentient closed, just before the run could save it. Background helpers just carry on."""
        if not self.app.config.subagents.enabled:
            return []
        rows = await self.app.store.fetchall(
            "SELECT * FROM subagents WHERE run_id = ? AND kind != 'reader' ORDER BY rowid", (run_id,))
        cut_off = {r["id"] for r in rows if r["status"] == "error" and r["state"]}  # the others have ended, well or not
        for r in rows:
            if r["background"] and r["id"] in cut_off:
                await self._pick_up(r["id"], background=True)
        out: list[dict] = []
        answered = {m.get("tool_call_id") for m in checkpoint or [] if m.get("role") == "tool"}
        waited_on = dict.fromkeys(
            r["parent_call_id"] for r in rows if not r["background"] and r["parent_call_id"]
            and r["parent_call_id"] not in answered and r["status"] != "running")
        for call_id in waited_on:
            group = [r for r in rows if r["parent_call_id"] == call_id]
            tasks: list[asyncio.Task] = []
            try:
                for r in group:
                    if r["id"] in cut_off and (t := await self._pick_up(r["id"], background=False, on_update=on_update)):
                        tasks.append(t)
                await asyncio.gather(*tasks)
            except asyncio.CancelledError:  # the run was stopped: so are its helpers, one just being picked up included
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if not self.closing:
                    await asyncio.gather(*(self.cancel(r["id"]) for r in group if r["id"] in cut_off))
                raise
            results = [await self._outcome(r["id"]) for r in group]
            asked = [{"goal": r["goal"], **({"context": r["context"]} if r["context"] else {})} for r in group]
            one = len(group) == 1
            name = "coordinate_goal" if group[0]["kind"] == "coordinator" else "delegate_task" if one else "delegate_tasks"
            out += [
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": call_id, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(asked[0] if one else {"tasks": asked})},
                }]},
                {"role": "tool", "tool_call_id": call_id, "name": name, "content": _short(
                    results[0] if one else {"results": results}, self.app.config.chat.tool_result_max_chars)},
            ]
        return out

    async def _report_to_chat(
        self, sub_id: str, goal: str, session_id: str, status: str, summary: str, error: str | None, files: list[str],
        *, untrusted: str = "",
    ) -> None:
        """``untrusted``: whose content the helper, or whoever started it, had read. The report then marks the chat."""
        short_goal = goal if len(goal) <= 120 else goal[:117] + "..."
        if status == "completed":
            body = f"**Background work finished:** {short_goal}\n\n{summary or '(no summary)'}"
            title = "Background work finished"
        else:
            body = f"**Background work stopped:** {short_goal}\n\n{error or 'It failed.'}"
            if summary:
                body += f"\n\n{summary}"
            title = "Background work stopped"
        if files:
            body += "\n\nFiles: " + ", ".join(files[:20])
        if await self.app.store.get_session(session_id) is None:
            return
        if untrusted:
            await self.app.agent.add_outside_report(session_id, body)
        else:
            await self.app.store.add_message(session_id, "assistant", body)
        with contextlib.suppress(Exception):
            await self.app.notify(
                "info",
                f"{title}: {short_goal}",
                title=title,
                payload={"subagent_id": sub_id, "session_id": session_id},
            )
