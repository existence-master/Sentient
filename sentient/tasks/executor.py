"""Execution of a single task run and structured result generation.

Uses ``Agent.run_loop`` (the shared tool-calling engine) with the ``executor`` role
and maps its typed events to v2 ProgressUpdates. The transcript is checkpointed to
``task_runs.messages`` after every tool result so a run can resume after a restart.
A run that calls ``ask_user`` stops after that round and raises ``RunPaused``; the
service parks it as ``waiting_for_user`` until the answer arrives (``tasks/ask.py``).
A run that read outside content (a tool result, or the event that started it) and then tries
to send something pauses the same way and asks first (ADR 0018). So does a run that reaches a tool set to Ask
(#139), unless the user already allowed that tool for this task or for a while (``sentient.agent.grants``).
A run that gets stuck (``tasks/stuck.py``) pauses the same way with a plain reason.
A try run (``run.dry_run``, #142) notes every call that would send, post, buy, delete, change or run something instead
of making it (``sentient/agent/dry_run.py``); its look-ups run for real, and what it noted is kept on the run.
The memories a run had in mind (facts in its prompt, facts memory tools returned that the model read) are kept on
the run as ``memory_sources``, merged across pauses, resumes and restarts (``sentient/memory/sources.py``). The pages,
emails, files and apps it used are kept the same way as ``sources`` (``sentient/agent/sources.py``, #291).
What code found each call really did (``sentient/agent/outcomes.py``, #165) is kept as ``checks``, saved as they come;
the service decides from them whether the run is done or needs attention.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any

from sentient.agent import dry_run, outcomes, preview, rule_levels, second_look
from sentient.agent.loop import (
    ASK_FIRST_KEY,
    CAN_PAUSE_KEY,
    Budget,
    LoopResult,
    action_call_history,
    browser_click_history,
    history_to_openai,
)
from sentient.agent.patience import Patience
from sentient.agent.second_look import BRIEF_FROM_KEY, TASK_REQUEST_KEY
from sentient.agent.sources import AnswerSources
from sentient.llm.events import TextDelta, ThinkingDelta, ToolCallEvent, ToolResultEvent, Usage
from sentient.llm.provider import ToolCall
from sentient.memory import act_until
from sentient.memory import scopes as memory_scopes
from sentient.memory.sources import MemorySources
from sentient.tasks import ask, checklist, continuity, email_inbox, limits, mcp_tasks, stuck
from sentient.tasks.jsonio import complete_json_object
from sentient.tasks.prompts import (
    CORE_HELPER_PLUGINS,
    EXCLUDED_PLUGINS,
    EXECUTOR_KICKOFF,
    RESULT_GENERATOR_SYSTEM_PROMPT,
    RESUME_NOTE,
    build_executor_prompt,
    build_second_look_request,
)
from sentient.tasks.schedule import get_tz
from sentient.tools import sensitive
from sentient.tools.base import ASKED_ADDRESSES_KEY, Risk, Tool, effective_risk
from sentient.tools.rules import hands_off, is_purchase, never_message, sends_out, untrusted_in

if TYPE_CHECKING:  # pragma: no cover
    from sentient.tasks.service import TaskService
    from sentient.tools.registry import ToolRegistry

log = logging.getLogger(__name__)

MAX_PROGRESS_RESULT_CHARS = 6000
# A run's time limit is checked before each model call. A tool or model call still running this long after the
# limit is cancelled (a hung call must not run forever) and the run asks whether to keep going, as at the limit.
HARD_DEADLINE_GRACE_S = 120.0
# While a run works, its ``last_activity_at`` is saved (and ``task.run_activity`` published) at most this often.
HEARTBEAT_S = 10.0
# Writing skills is the evolution reviewer's job; inside a run it only distracts small models.
EXECUTOR_EXCLUDED_TOOLS = {"skill_save"}
MAX_CONTINUE_NUDGES = 2
MISSING_TOOLS_NOTE = "This plan needs something Sentient can't do yet. Open the task to change it."
CONTINUE_NUDGE = (
    "You described what you will do next but did not do it. Carry out the remaining plan steps now by calling "
    "the tools. When everything is done, reply with a short summary of what you actually did."
)
_ANNOUNCE_RE = re.compile(
    r"\b(?:I will|I'll|I am going to|I'm going to|let me|let's|now I will|next,? I will|I shall)\s+"
    r"(?:now\s+|then\s+|next\s+)?(?:proceed|create|write|save|start|begin|go ahead|draft|compose|generate|"
    r"make|put|store|send|update|add|fetch|search|check|record|note|try|attempt)\b",
    re.IGNORECASE,
)
_DONE_RE = re.compile(
    r"\b(?:saved|created|written|wrote|done|completed|finished|sent|updated|added|here is|here's)\b", re.IGNORECASE
)


_ADDRESS_RE = re.compile(r"https?://[^\s<>\"'\u201c\u201d]+", re.IGNORECASE)


def addresses_in(request: str) -> list[str]:
    """The web addresses the user's request names, without the punctuation of the sentence around them."""
    return list(dict.fromkeys(a.rstrip(".,;:!?)]}") for a in _ADDRESS_RE.findall(request or "")))


def announces_unfinished_work(text: str) -> bool:
    """True for a short final answer that only announces the next step ("I will now write the poem...")."""
    if not text or len(text) > 1200:
        return False
    return bool(_ANNOUNCE_RE.search(text[:500])) and not _DONE_RE.search(text)


class RunFailed(RuntimeError):
    """A run ended without a usable final answer."""


def run_budget(config: Any) -> Budget:
    """The token and cost limits of one swarm run (``tasks.max_tokens_per_run``, ``tasks.max_cost_per_run_usd``)."""
    return Budget(max_tokens=config.tasks.max_tokens_per_run, max_cost_usd=config.tasks.max_cost_per_run_usd)


class RunPaused(Exception):
    """The run asked the user a question (``ask_user``) and waits for the answer."""

    def __init__(self, question: dict):
        super().__init__(question.get("question") or "")
        self.question = question


class RunHeld(Exception):
    """The user paused the task while this run worked: it stopped at a safe point, before a model or tool call (#408).
    The service holds it (``TaskService._hold_run``) until the task is resumed."""


def is_first_retry_attempt(run: dict) -> bool:
    """A run created by 'retry' that has not been resumed after a restart yet."""
    return bool(run.get("retry_of")) and not int(run.get("resume_count") or 0)


def truncate(value: Any, limit: int = MAX_PROGRESS_RESULT_CHARS) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + " ... [truncated]"
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        text = str(value)
    if len(text) <= limit:
        return value
    return text[:limit] + " ... [truncated]"


def select_tools(
    registry: ToolRegistry, requested: list[str], *, include_core: bool = True
) -> tuple[list[str], dict[str, list[str]], list[str]]:
    """Tool names for the plugins named in a plan (plugin ids, or tool names by mistake).

    Returns ``(tool_names, {plugin_id: [tool names]}, missing)``. Core helpers (memory,
    time, files, skills) are added with read/write tools only. The tasks plugin is
    never included, so a run cannot spawn more tasks.
    """
    plugins = {p.id: p for p in registry.plugins()}
    by_tool = {t.name: t.plugin for t in registry.tools()}
    wanted: list[str] = []
    missing: list[str] = []
    for raw in requested:
        key = str(raw or "").strip()
        if not key or key.lower() in {"none", "null"}:
            continue
        pid = key if key in plugins else key.lower() if key.lower() in plugins else by_tool.get(key)
        if pid is None:
            if key not in missing:
                missing.append(key)
            continue
        if pid in EXCLUDED_PLUGINS or pid in wanted:
            continue
        wanted.append(pid)
    tool_map: dict[str, list[str]] = {}

    def usable(t) -> bool:  # registered, not excluded and not behind a "never" rule (ADR 0016)
        return registry.get(t.name) is not None and t.name not in EXECUTOR_EXCLUDED_TOOLS and not registry.is_blocked(t)

    for pid in wanted:
        names = [t.name for t in plugins[pid].tools if usable(t)]
        if names:
            tool_map[pid] = names
    if include_core:
        for pid in CORE_HELPER_PLUGINS:
            if pid in plugins and pid not in tool_map:
                names = [t.name for t in plugins[pid].tools if usable(t) and t.risk <= Risk.write]
                if names:
                    tool_map[pid] = names
    tool_names = [n for names in tool_map.values() for n in names]
    return tool_names, tool_map, missing


class ProgressMapper:
    """Turns streamed agent events into persisted ProgressUpdates."""

    def __init__(self, svc: TaskService, task_id: str, run_id: str, checks: list[dict] | None = None):
        self.svc = svc
        self.task_id = task_id
        self.run_id = run_id
        self.checks: list[dict] = list(checks or [])  # outcome checks so far, carried across pauses (#165)
        self.thought = ""
        self.text = ""
        self.warned = False  # the context warning goes into the log once per run

    async def _emit(self, message: dict) -> None:
        await self.svc.progress(self.task_id, self.run_id, message)

    async def flush_thought(self) -> None:
        text, self.thought = self.thought.strip(), ""
        if text:
            await self._emit({"type": "thought", "content": text})

    async def handle(self, event: Any, messages: list[dict]) -> None:
        if isinstance(event, ThinkingDelta):
            self.thought += event.text
        elif isinstance(event, TextDelta):
            self.text += event.text
        elif isinstance(event, ToolCallEvent):
            await self.flush_thought()
            narration, self.text = self.text.strip(), ""
            if narration:  # text the model wrote before calling tools is its reasoning
                await self._emit({"type": "thought", "content": narration})
            await self._emit({"type": "tool_call", "tool_name": event.name, "parameters": event.arguments})
        elif isinstance(event, ToolResultEvent):
            # a call handed to the user (#140) keeps its whole preview: the run log shows it to finish from
            shown = event.result if rule_levels.is_handed_off(event.result) else truncate(event.result)
            await self._emit({"type": "tool_result", "tool_name": event.name, "result": shown, "is_error": event.is_error,
                              **({"check": event.check} if event.check else {})})
            if event.check:  # what really happened (#165), saved at once so a restart keeps it
                self.checks.append(event.check)
                await self.svc.repo.update_run(self.run_id, {"checks": self.checks})
            # run_loop appends the tool message right after yielding this event; include it now
            tool_msg = {
                "role": "tool",
                "tool_call_id": event.call_id,
                "name": event.name,
                "content": json.dumps(event.result, ensure_ascii=False, default=str),
            }
            await self.svc.repo.update_run(self.run_id, {"messages": [*messages, tool_msg]})
        elif isinstance(event, Usage):
            # context meter (#131): live on the running task (all null when this model's context length is unknown,
            # e.g. after a fallback, so the window clears an older meter); the warning is also kept in the log
            self.svc.app.bus.publish("task.run_context", {
                "task_id": self.task_id, "run_id": self.run_id, "used": event.context_used,
                "length": event.context_length, "percent": event.context_percent, "warning": event.context_warning,
            })
            if event.context_warning and not self.warned:
                self.warned = True
                await self._emit({"type": "info", "content": event.context_warning})
        # Error is reported once by the service when the run finishes.


async def _earlier_section(svc: TaskService, task: dict, run: dict) -> tuple[str, bool]:
    """What the last runs of a recurring task found and its notepad, logged once on the run (``tasks/continuity.py``),
    and whether there was anything to remember."""
    if not continuity.applies(task):
        return "", False
    runs = await continuity.earlier_runs(svc.repo, task["id"], run["id"], get_tz(svc.tz_name()))
    notepad = continuity.clean_notepad(task.get("notepad"))
    if runs or notepad:
        what = [f"{len(runs)} earlier run{'s' if len(runs) != 1 else ''}"] if runs else []
        what += ["its notepad"] if notepad else []
        await svc.progress(task["id"], run["id"], {
            "type": "info", "content": f"Remembering {' and '.join(what)}, so it reports only what is new.",
        })
    return continuity.prompt_section(runs, notepad), bool(runs or notepad)


async def _executor_system_prompt(
    svc: TaskService, task: dict, run: dict, plan: list[dict], tool_map: dict[str, list[str]]
) -> tuple[str, list[dict], str]:
    """The executor's system prompt, the recalled facts put into it and the kickoff message."""
    app = svc.app
    cfg = app.config.assistant
    tz = get_tz(svc.tz_name())
    facts: list[dict] = []
    if app.memory is not None:
        query = " ".join(
            str(x) for x in (task.get("name"), task.get("description"), (run.get("trigger_data") or {}).get("subject")) if x
        )[:500]
        try:
            scopes = memory_scopes.recall_scopes(memory_scopes.of_task(task))  # the task's scope plus always (#155)
            facts = [f for f in await app.memory.recall(query, scopes=scopes, for_action=True) if f.get("content")]
        except Exception as exc:
            log.debug("memory recall for task %s skipped: %s", task["id"], exc)
    earlier, remembered = await _earlier_section(svc, task, run)
    # small models follow the plan's wording; the kickoff repeats "only what is new" where they look last
    kickoff = EXECUTOR_KICKOFF + (continuity.KICKOFF_NOTE if remembered else "")
    return build_executor_prompt(
        assistant_name=cfg.name or "Sentient",
        user_name=cfg.user_name or "User",
        user_location=cfg.location or "Not specified",
        current_time=svc.now().astimezone(tz).strftime("%Y-%m-%d %H:%M:%S %Z (%A)"),
        task_id=task["id"],
        run_id=run["id"],
        name=task.get("name") or "",
        description=task.get("description") or "",
        plan=plan,
        # a task by email reads its email as the event that started it: marked as outside content (#159)
        original_context=_brief_context(task),
        trigger_event_data=run.get("trigger_data") or (
            email_inbox.email_of_task(task) if email_inbox.is_email_task(task) else None),
        memories=[f["content"] + act_until.note(f, tz) for f in facts],
        tool_map=tool_map,
        earlier=earlier,
        mark_outside_content=app.config.chat.mark_outside_content,
        trigger_source=_trigger_source(app, task, run),
        confirmed=checklist.prompt_lines(task),
    ), facts, kickoff


def _brief_context(task: dict) -> dict | None:
    """A task's original context for the executor's brief, without the email of a task by email (it goes in as the
    trigger data, marked as outside content)."""
    context = task.get("original_context")
    if email_inbox.is_email_task(task):
        return {k: v for k, v in (context or {}).items() if k != "email"}
    return context


def _trigger_source(app: Any, task: dict, run: dict) -> str:
    """The app whose event started this run ("Gmail"), or "" for runs nobody outside started (ADR 0018). A task made
    from an email (#159) is started by that email, in every run."""
    if email_inbox.is_email_task(task):
        return email_inbox.app_name(task)
    if mcp_tasks.is_mcp_task(task):  # an MCP app's task is started by that app, in every run (#443)
        return mcp_tasks.app_name(task)
    if not run.get("trigger_data"):
        return ""
    source = str((task.get("schedule") or {}).get("source") or "")
    plugin = app.registry.plugin(source) if source else None
    return getattr(plugin, "display_name", None) or source or "the event that started it"


async def _run_approved_call(
    svc: TaskService, task_id: str, run_id: str, ctx: Any, checkpoint: list[dict], model: str | None = None
) -> tuple[list[dict], dict | None]:
    """Run the held call the user said yes to (ADR 0018), once: the mark is saved away before the call starts, so a
    restart in the middle never repeats it, and the saved placeholder then says the outcome is unknown
    (``ask.INTERRUPTED_NOTE``). The call's result replaces that placeholder.

    Returns ``(messages, action)``: ``action`` is the code-recorded evidence for the call (#492), or None when the
    tool has no clear outcome. A resumed segment gets it as history, so a summary ("I sent the email") is never
    "corrected" for an action the run really took."""
    taken = ask.take_approved(checkpoint)
    if taken is None:
        return checkpoint, None
    messages, call = taken
    await svc.repo.update_run(run_id, {"messages": messages})
    if call is None:
        return messages, None
    await svc.progress(task_id, run_id, {"type": "tool_call", "tool_name": call["name"], "parameters": call["arguments"]})
    res, is_error, content = await svc.app.agent.run_tool(ToolCall(**call), ctx, role="executor", model=model)
    handed = rule_levels.is_handed_off(res)  # set to "Hand it to me" while the run waited (#140): handed over
    tool = svc.app.registry.get(call["name"])
    check = await svc.app.agent.check_outcome(tool, call["arguments"], res, is_error, ctx) if tool is not None else None
    await svc.progress(task_id, run_id, {
        "type": "tool_result", "tool_name": call["name"], "result": res if handed else truncate(res), "is_error": is_error,
        **({"check": check} if check else {}),
    })
    if check:
        await add_check(svc, run_id, check)
    if handed:
        task = await svc.repo.get_task(task_id)
        if task is not None:
            await notify_handed_off(svc, task, [res])
    action = outcomes.action_call(
        tool, call["arguments"], res, ran=True, declined=False, is_error=is_error, err=None, check=check
    )
    messages = ask.fill_result(messages, call["id"], content)
    await svc.repo.update_run(run_id, {"messages": messages})
    return messages, action


def _spent(state: dict, budget: Budget, started: float) -> dict:
    """Add this segment's steps, tokens, cost and active seconds to the run's stored limits."""
    used = state["used"]
    used.update(
        steps=budget.steps, tokens=budget.tokens, cost_usd=budget.cost_usd,
        seconds=used["seconds"] + (time.monotonic() - started),
    )
    return state


async def execute_single(
    svc: TaskService, task: dict, run: dict, *, resume: bool = False, answered: bool = False
) -> LoopResult:
    """Run (or continue) one task run. ``answered``: the checkpoint already holds the user's answer to
    ``ask_user`` (or to a limit question), so it continues without the restart note. Raises ``RunPaused``
    when the run asks a question or reaches one of its limits (``tasks/limits.py``), and ``RunHeld`` when the user
    paused the task (#408): it stops before its next model or tool call, with every finished step in its transcript."""
    app = svc.app
    assert app.agent is not None
    task_id, run_id = task["id"], run["id"]
    if svc.holding(run_id):  # paused before it started (it waited for a free slot): no recall, no model call
        raise RunHeld()
    state = limits.load(run, app.config)
    used, limit = state["used"], state["max"]
    started = time.monotonic()
    remaining_s = max(limit["seconds"] - used["seconds"], 0)
    # One budget for the whole run (continue nudges included), carried across pauses in ``state``. Its deadline is
    # checked before each model call, so a call in flight may finish; the hard deadline below catches a hung one.
    budget = Budget(
        max_tokens=int(limit["tokens"]), max_cost_usd=float(limit["cost_usd"]),
        tokens=int(used["tokens"]), cost_usd=float(used["cost_usd"]), steps=int(used["steps"]),
        deadline=started + remaining_s,
    )
    result = LoopResult()
    messages: list[dict] = []
    asking: dict[str, Any] = {}
    sources = MemorySources(run.get("memory_sources"))  # what the run had in mind so far (before a pause or restart)
    read = AnswerSources(run.get("sources"))  # pages, emails, files and apps it used so far (#291)
    # active time only (waiting for an answer is not counted), plus a grace so a slow call can finish first
    hard = asyncio.timeout(remaining_s + HARD_DEADLINE_GRACE_S)
    cfg = app.config.tasks
    watch = stuck.Watch(
        app.registry, stall_s=float(cfg.stuck_after_minutes) * 60, error_limit=int(cfg.stuck_after_repeated_errors)
    )
    # no activity for stall_s cancels the call in flight and the run pauses as stuck; every streamed event resets it
    stall = asyncio.timeout(watch.stall_s or None)
    clock = asyncio.get_running_loop()
    beat = {"at": time.monotonic()}

    async def alive(event: Any) -> None:
        watch.see(event)
        if watch.stall_s:
            stall.reschedule(clock.time() + watch.stall_s)
        if time.monotonic() - beat["at"] >= HEARTBEAT_S:
            beat["at"] = time.monotonic()
            await svc.heartbeat(task_id, run_id)

    async def waited(seconds: float) -> None:
        """The run stood still for the internet or its model (#669): none of its clocks count that."""
        nonlocal started
        mapper.text = mapper.thought = ""  # what the model wrote before it was cut off: it writes that again
        started += seconds
        assert budget.deadline is not None
        budget.deadline += seconds
        if (at := hard.when()) is not None:
            hard.reschedule(at + seconds)
        await alive(None)

    async def tell(text: str) -> None:
        await svc.progress(task_id, run_id, {"type": "info", "content": text})

    try:
        async with hard, stall:
            plan = run.get("plan") or task.get("plan") or []
            requested = [str(s.get("tool", "")) for s in plan if isinstance(s, dict)]
            tool_names, tool_map, missing = select_tools(app.registry, requested)
            if missing:
                detail = (
                    f"The plan mentions tools that are not available: {', '.join(missing)}. "
                    "The executor will work around them."
                )
                log.warning("Task %s run %s: %s", task_id, run_id, detail)
                await svc.progress(task_id, run_id, {
                    "type": "info",
                    "content": MISSING_TOOLS_NOTE,
                    "detail": detail,
                })

            ctx = app.agent.tool_context(None, "task")
            ctx.memory_scope = memory_scopes.of_task(task)  # what it recalls and saves (#155)
            # CAN_PAUSE_KEY: an "ask" rule holds the call and the run pauses to ask, instead of failing (#139)
            ctx.extra.update({"task_id": task_id, "run_id": run_id, ask.STATE_KEY: asking, CAN_PAUSE_KEY: True})
            if task.get("source") == "user":
                ctx.extra[ASKED_ADDRESSES_KEY] = addresses_in(task.get("original_prompt") or "")
            if task.get("browser_profile"):  # the browser tools use the task's profile (docs/API.md section 12)
                ctx.extra["browser_profile"] = task["browser_profile"]
            if continuity.applies(task):
                ctx.extra[continuity.PLUGIN_ID] = True
            if run.get("dry_run"):  # a try run: calls that change something are noted, saved on the run as they come
                ctx.extra[dry_run.KEY] = trying(svc, run)
            if checklist.asks_first(task):  # the routine's checklist says ask before sending or running anything (#161)
                ctx.extra[ASK_FIRST_KEY] = True
            if email_inbox.is_email_task(task):  # its brief was written from an email, not by the user (#159)
                ctx.extra[BRIEF_FROM_KEY] = email_inbox.app_name(task)
            elif mcp_tasks.is_mcp_task(task):  # its brief was written from an app's prompt, not by the user (#443)
                ctx.extra[BRIEF_FROM_KEY] = mcp_tasks.app_name(task)
            else:  # what the second look's model check compares a send or a code run with (#455)
                ctx.extra[TASK_REQUEST_KEY] = build_second_look_request(
                    name=task.get("name") or "", description=task.get("description") or "",
                    original_prompt=task.get("original_prompt") or "", plan=plan, confirmed=checklist.prompt_lines(task),
                )
            checkpoint = run.get("messages") if resume else None
            if isinstance(checkpoint, list) and checkpoint:
                if svc.holding(run_id):  # paused before an approved call ran: it runs once the task is resumed
                    raise RunHeld()
                if (profile := stuck.profile_in(checkpoint)) in app.config.browser.profiles:
                    ctx.extra["browser_profile"] = profile  # the one it was using, not the task's own again (#111)

                def helper_moved(_id: str, _text: str) -> None:
                    if watch.stall_s:
                        stall.reschedule(clock.time() + watch.stall_s)

                # helpers a restart cut off finish first, so the run reads their work instead of redoing it (#577)
                if helped := await app.subagents.finish_for_run(run_id, helper_moved, checkpoint=checkpoint):
                    checkpoint = [*checkpoint, *helped]
                    await svc.repo.update_run(run_id, {"messages": checkpoint})
                    await svc.progress(task_id, run_id, {
                        "type": "info", "content": "A helper that was cut off by the restart finished its part."})
                checkpoint, _ = await _run_approved_call(
                    svc, task_id, run_id, ctx, checkpoint, model=task.get("model") or None
                )
                # The resumed checkpoint holds this segment's whole action history: the approved call ran before
                # it (its result is already recorded in the checkpoint), and so did every earlier action call.
                # Rebuild it all, so a true summary of any of them is never "corrected" (#492 review).
                result.action_call_history.extend(action_call_history(checkpoint, app.registry))
                result.browser_click_history.extend(browser_click_history(checkpoint))
                messages = app.agent.mark_outside_messages(history_to_openai(checkpoint))
                if not answered and not is_first_retry_attempt(run):  # a retry's checkpoint already has its note
                    messages.append({"role": "user", "content": RESUME_NOTE})
            else:
                system, facts, kickoff = await _executor_system_prompt(svc, task, run, plan, tool_map)
                sources.add_facts(facts)
                messages = [{"role": "system", "content": system}, {"role": "user", "content": kickoff}]
                await svc.repo.update_run(run_id, {
                    "messages": messages, "memory_sources": await sources.resolve(app.store),
                })

            asking["asked"] = ask.count_questions(messages)
            # outside content in play: the event that started the run, or a tool result earlier in it (ADR 0018)
            ctx.untrusted = _trigger_source(app, task, run) or untrusted_in(messages, app.registry)
            if app.registry.get(ask.ASK_TOOL) is not None:
                tool_names = [*tool_names, ask.ASK_TOOL]
            if continuity.applies(task) and app.registry.get(continuity.NOTEPAD_TOOL) is not None:
                tool_names = [*tool_names, continuity.NOTEPAD_TOOL]
            mapper = ProgressMapper(svc, task_id, run_id, (await svc.repo.get_run(run_id) or run).get("checks"))
            checked = (run.get("trigger_data") or {}).get("script_result")
            if checked is not None:  # a check script started this run: what it found is part of an answer (#322)
                result.findings.append(("check_script", "The check", checked))
            patience = Patience(
                cfg.wait_for_model_hours * 3600.0, tell, waited, stop=lambda: svc.holding(run_id)  # Pause still works
            )
            for attempt in range(MAX_CONTINUE_NUDGES + 1):
                rounds = int(limit["steps"]) - budget.steps
                if rounds <= 0:  # every step of this run is used
                    result.hit_step_limit = True
                    break
                async for event in app.agent.run_loop(
                    messages,
                    ctx,
                    result=result,
                    role="executor",
                    model=task.get("model") or None,
                    tool_names=tool_names,
                    max_rounds=rounds,
                    use_approvals=False,  # v2: approving the plan is the approval
                    source="task",
                    stop=lambda: (
                        bool(asking.get("question")) or result.needs_ok is not None or watch.reason is not None
                    ),
                    budget=budget,
                    interrupt=lambda: svc.holding(run_id),  # the task was paused: stop at the next safe point (#408)
                    patience=patience,
                ):
                    await alive(event)
                    await mapper.handle(event, messages)
                    noted = isinstance(event, ToolResultEvent) and isinstance(event.result, dict) and bool(
                        event.result.get("try_run"))  # a try run's noted call used nothing (#142)
                    if isinstance(event, ToolResultEvent) and not event.is_error and not noted:
                        seen, read_before = len(sources), read.items()
                        sources.add_tool_result(
                            event.name, app.agent.delivered_rows(event.result, result.tool_result_limit)
                        )
                        app.agent.add_answer_source(read, event.name, event.result)
                        changed: dict[str, Any] = {}
                        if len(sources) > seen:  # saved at once, so a restart keeps it
                            changed["memory_sources"] = await sources.resolve(app.store)
                        if (read_now := read.items()) != read_before:  # a new page, email or file, or an app's tool
                            changed["sources"] = read_now
                        if changed:
                            await svc.repo.update_run(run_id, changed)
                await mapper.flush_thought()
                if result.paused or result.stopped_by_budget or result.interrupted:
                    break
                if result.from_findings:  # no answer even after asking again: the loop answered from the results
                    await svc.progress(task_id, run_id, {
                        "type": "info",
                        "content": "The executor gave no final answer, so the answer lists what its steps found.",
                    })
                    break
                announced = (result.text or "").strip()
                if (
                    attempt >= MAX_CONTINUE_NUDGES or result.error or result.hit_step_limit
                    or not announces_unfinished_work(announced)
                ):
                    break
                # small local models sometimes stop after announcing the next step: ask once more to actually do it
                messages.append({"role": "assistant", "content": announced})
                messages.append({"role": "user", "content": CONTINUE_NUDGE})
                await svc.progress(task_id, run_id, {
                    "type": "info",
                    "content": "The executor described its next step without doing it, so I asked it to carry on.",
                })
    except TimeoutError:
        if stall.expired():
            watch.stalled()
            log.warning("task run %s made no progress for %ss; the call in flight was cancelled", run_id, watch.stall_s)
        elif not hard.expired():
            raise
        else:
            log.warning("task run %s passed its hard time limit; the call in flight was cancelled", run_id)
        # The transcript keeps every finished step; a tool call left without its result is dropped when the run
        # resumes (history_to_openai), so the model simply makes it again.
    except asyncio.CancelledError:
        # shutdown or Cancel: keep what this segment used so a resumed run still counts it. The write is shielded
        # and awaited, so it lands before the run's task ends even if it is cancelled again.
        save = asyncio.ensure_future(svc.repo.update_run(run_id, {"limits": _spent(state, budget, started)}))
        try:
            await asyncio.shield(save)
        except asyncio.CancelledError:
            await save
        raise
    _spent(state, budget, started)
    await svc.repo.update_run(run_id, {"limits": state, **({"messages": messages} if messages else {})})

    if result.handed_off:  # "Hand it to me" (#140): what the run prepared reaches the user even if it stops later
        await notify_handed_off(svc, task, result.handed_off)
        result.handed_off = []  # a run that pauses and resumes shares this result: notify each one once
    if result.interrupted:  # the task was paused: the transcript above is where it carries on from (#408)
        raise RunHeld()
    if result.stopped_by_rule:  # an "ask" rule stopped a run that can't pause; say which and how to change it
        raise RunFailed(result.stopped_by_rule)
    # the loop breaker: the same call kept getting the same result. A repeated error is stuck; anything else fails.
    if result.stopped_by_repeat and not watch.repeated():
        raise RunFailed(f"{result.stopped_by_repeat} Edit the task to add what it needs, or retry it.")
    # One question at a time, each with its own pending_question keys: ask_user's own question first, then a call
    # held after outside content (its yes runs that exact call), then stuck (seen again later if it still is).
    if result.paused and result.needs_ok is not None and not asking.get("question"):
        # it read outside content, or a tool is set to Ask (#139): ask before that call
        raise RunPaused(ask.held_pending(result.needs_ok, app.config.tools.approvals))
    if watch.reason and not asking.get("question"):  # stuck: ask what to do (tasks/stuck.py)
        raise RunPaused(stuck.pending(watch.kind or "stalled", watch.reason, watch.page))
    if result.paused:
        raise RunPaused({
            "question": asking["question"],
            "options": asking.get("options") or [],
            "tool_call_id": asking.get("tool_call_id") or ask.last_call_id(messages),
        })
    reached = (
        "seconds" if hard.expired()
        else budget.over() if result.stopped_by_budget
        else "steps" if result.hit_step_limit
        else None
    )
    if reached:  # a limit: ask whether to keep going (tasks/limits.py)
        raise RunPaused(limits.pending(state, reached))
    if result.error:
        raise RunFailed(f"Executor agent failed: {result.error}")
    final = (result.text or "").strip()
    if not final:
        raise RunFailed(
            "Agent finished execution without providing a final answer as required by its instructions. "
            "The task may be incomplete."
        )
    await svc.progress(task_id, run_id, {"type": "final_answer", "content": final})
    return result


async def add_check(svc: TaskService, run_id: str, check: dict) -> None:
    """Add one outcome check (#165) to what the run has saved."""
    run = await svc.repo.get_run(run_id) or {}
    await svc.repo.update_run(run_id, {"checks": [*(run.get("checks") or []), check]})


def trying(svc: TaskService, run: dict) -> dry_run.DryRun:
    """The try-run notes of ``run``, carried on from what it noted before a pause or restart and saved as they grow."""
    run_id = run["id"]

    async def save(actions: list[dict]) -> None:
        await svc.repo.update_run(run_id, {"would_do": actions})

    return dry_run.DryRun(run.get("would_do"), on_change=save)


def fixed_call_of(task: dict) -> dict | None:
    """``original_context.fixed_call`` of a task the user approved as one exact tool call, else None."""
    call = (task.get("original_context") or {}).get("fixed_call")
    return call if isinstance(call, dict) and call.get("tool") else None


async def _ask_about_numbers(svc: TaskService, run: dict, tool: Tool, arguments: dict, ctx: Any) -> bool:
    """Pause a fixed call that would send a card, bank or ID number until the user says yes to exactly that (#575).
    The yes to the call itself came from a card that didn't point the number out. A saved secret fails the run. True when it wasn't asked about because a "Hand it
    to me" rule gives the call to the user: it must then be handed over, even if the rule changes meanwhile."""
    risk = await effective_risk(tool, arguments, ctx)
    numbers = sensitive.check(tool, risk, arguments, ctx)
    if numbers.refusal:
        raise RunFailed(numbers.refusal)
    if not numbers.warning:
        return False
    if hands_off(svc.app.approvals.rule(tool), risk):
        return True
    # the call and a placeholder result, the shape an answered question marks as approved (``ask.approve_call``). The
    # id names this run, so a yes given to an earlier run never counts for its retry; the arguments are the task's own
    call_id = f"fixed-{run['id']}"
    _, approved = ask.take_approved(run.get("messages") or []) or (None, None)
    if (approved or {}).get("id") == call_id:
        return False
    await svc.repo.update_run(run["id"], {"messages": [
        {"role": "assistant", "content": "", "tool_calls": [ToolCall(id=call_id, name=tool.name, arguments={}).to_openai()]},
        {"role": "tool", "tool_call_id": call_id, "name": tool.name, "content": ask.paused_content()},
    ]})
    shown = sensitive.mask_in(arguments)
    label = svc.app.approvals.label(tool, svc.app.registry)
    raise RunPaused(ask.held_pending({
        "call_id": call_id, "question": second_look.question(label, numbers.warning, shown),
        "preview": preview.build(tool.name, shown),
    }, svc.app.config.tools.approvals))


async def execute_fixed_call(svc: TaskService, task: dict, run: dict, *, resume: bool = False) -> LoopResult:
    """Run the one tool call the user approved, with exactly the stored arguments: no planner, no executor model,
    so nothing can change them. Lasting "never" rules still apply (ADR 0016): the run fails with the rule's
    message instead of calling the tool. A run interrupted mid-call is never repeated on resume."""
    app = svc.app
    call = fixed_call_of(task) or {}
    name = str(call.get("tool") or "")
    arguments = dict(call.get("arguments") or {})
    task_id, run_id = task["id"], run["id"]
    if resume and any((e.get("message") or {}).get("type") == "tool_call" for e in await svc.repo.events(run_id)):
        raise RunFailed("Sentient restarted while doing this, so it did not do it again. Check whether it went through.")
    tool = app.registry.get(name)
    if tool is None:
        raise RunFailed(f"The tool {name} is not available, so nothing was done.")
    if app.approvals.rule(tool) == "never":
        raise RunFailed(never_message(app.approvals.label(tool, app.registry)))
    ctx = app.agent.tool_context(None, "task") if app.agent is not None else None
    if ctx is not None:
        ctx.extra.update({"task_id": task_id, "run_id": run_id})
        ctx.memory_scope = memory_scopes.of_task(task)
        if task.get("browser_profile"):
            ctx.extra["browser_profile"] = task["browser_profile"]
    if tool.plugin in app.approvals.read_only():  # a Read only connection (#141) refuses it like a "never" rule
        refusal = app.approvals.read_only_refusal(tool, await effective_risk(tool, arguments, ctx), app.registry)
        if refusal:
            raise RunFailed(refusal)
    hand_over = not run.get("dry_run") and await _ask_about_numbers(svc, run, tool, arguments, ctx)
    if svc.holding(run_id):  # paused before its one call started (#408); once it has started, it runs to the end
        raise RunHeld()
    await svc.progress(task_id, run_id, {"type": "tool_call", "tool_name": name, "parameters": arguments})
    risk = await effective_risk(tool, arguments, ctx) if run.get("dry_run") else None
    if risk is not None and dry_run.simulates(tool, risk, outgoing=sends_out(tool, risk, arguments, ctx)):
        # a try run (#142): note the call instead of making it, unless it would fail on its arguments anyway
        if (bad := dry_run.invalid(tool, name, arguments)) is not None:
            raise RunFailed(str(bad["error"]))
        plugin = app.registry.plugin(tool.plugin)
        result = await trying(svc, run).record(
            tool, name, arguments, risk, purchase=await is_purchase(tool, arguments, ctx, risk),
            asks=bool(sensitive.check(tool, risk, arguments, ctx).warning) or (
                app.approvals.rule(tool) in {"ask", "if_asked"} and not await app.approvals.granted(tool, risk, arguments, ctx)),
            app=getattr(plugin, "display_name", None) or tool.plugin,
            at=svc.now_iso(),
        )
        await svc.progress(task_id, run_id, {"type": "tool_result", "tool_name": name, "result": result, "is_error": False})
        return LoopResult(text=dry_run.NOTED, tool_calls=1, tools_used=[tool.plugin])
    risk = risk if risk is not None else await effective_risk(tool, arguments, ctx)
    if (hand_over or hands_off(app.approvals.rule(tool), risk)) and app.agent is not None and ctx is not None:
        # "Hand it to me" (#140): the approved call is prepared for the user, never run
        handed = await app.agent.hand_off(tool, arguments, ctx, risk)
        await svc.progress(task_id, run_id, {"type": "tool_result", "tool_name": name, "result": handed, "is_error": False})
        final = handed_off_text([handed])
        await svc.progress(task_id, run_id, {"type": "final_answer", "content": final})
        await notify_handed_off(svc, task, [handed])
        return LoopResult(text=final, tool_calls=1, tools_used=[tool.plugin], handed_off=[handed])
    try:
        result = await tool.call(ctx, arguments)
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    is_error = isinstance(result, dict) and bool(result.get("error"))
    check = await app.agent.check_outcome(tool, arguments, result, is_error, ctx) if app.agent is not None else None
    await svc.progress(task_id, run_id, {
        "type": "tool_result", "tool_name": name, "result": truncate(result), "is_error": is_error,
        **({"check": check} if check else {}),
    })
    if check:
        await add_check(svc, run_id, check)
    if is_error:
        raise RunFailed(str(result["error"]))
    final = str(call.get("done_text") or "Done.")
    await svc.progress(task_id, run_id, {"type": "final_answer", "content": final})
    return LoopResult(text=final, tool_calls=1, tools_used=[tool.plugin])


def handed_off_text(items: list[dict]) -> str:
    """A run's answer when its only action was handed to the user (#140)."""
    names = ", ".join(str(i.get("label") or i.get("title") or "it") for i in items)
    return f"Ready for you: you set {names} to Hand it to me, so Sentient prepared it and didn't do it itself."


async def notify_handed_off(svc: TaskService, task: dict, items: list[dict]) -> None:
    """One "Ready for you" notification per call a task handed to the user (#140), with what it prepared, so it can be
    finished from the notification even when the task's answer doesn't repeat it. Never raises."""
    for item in items:
        shown = item.get("preview") if isinstance(item.get("preview"), dict) else None
        body = preview.as_text(shown) or "\n".join(
            f"{d.get('label')}: {d.get('value')}" for d in item.get("details") or [] if isinstance(d, dict)
        )
        what = (shown or {}).get("title") or item.get("title") or "an action"
        message = (f"{task.get('name') or 'A task'} prepared this for you to finish yourself, because "
                   f"{item.get('label') or 'it'} is set to Hand it to me.")
        await svc._notify(task, f"{message}\n\n{body}".strip(), f"Ready for you: {what}", "handed_off",
                          {"hand_off": item})


# ---------------------------------------------------------------------------- results
def _link_list(value: Any) -> list[dict]:
    out = []
    for item in value if isinstance(value, list) else []:
        if isinstance(item, str) and item.strip():
            out.append({"url": item.strip(), "description": ""})
        elif isinstance(item, dict) and item.get("url"):
            out.append({"url": str(item["url"]), "description": str(item.get("description") or "")})
    return out


def _file_list(value: Any) -> list[dict]:
    out = []
    for item in value if isinstance(value, list) else []:
        if isinstance(item, str) and item.strip():
            out.append({"filename": item.strip(), "description": ""})
        elif isinstance(item, dict) and (item.get("filename") or item.get("name")):
            out.append({
                "filename": str(item.get("filename") or item.get("name")),
                "description": str(item.get("description") or ""),
            })
    return out


def normalize_result(data: Any, fallback_summary: str) -> dict:
    data = data if isinstance(data, dict) else {}
    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = fallback_summary
    return {
        "summary": summary,
        "links_created": _link_list(data.get("links_created")),
        "links_found": _link_list(data.get("links_found")),
        "files_created": _file_list(data.get("files_created")),
        "tools_used": [str(t) for t in data.get("tools_used") or [] if isinstance(t, str)],
    }


def _written_files(messages: list[dict]) -> list[str]:
    names: list[str] = []
    for m in messages or []:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") not in {"file_write", "document_create"}:
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(args, dict) and args.get("name") and args["name"] not in names:
                names.append(str(args["name"]))
    return names


async def generate_result(
    svc: TaskService,
    task: dict,
    run_id: str,
    *,
    loop_result: LoopResult | None = None,
    aggregated: list[Any] | None = None,
) -> dict:
    """Port of v2 generate_task_result: the ``fast`` role writes the structured report."""
    app = svc.app
    run = await svc.repo.get_run(run_id) or {}
    updates = await svc.repo.events(run_id)
    execution_log: list[dict] = []
    final_answer = ""
    for u in updates:
        msg = dict(u.get("message") or {})
        if msg.get("type") == "thought":
            continue
        if msg.get("type") == "final_answer":
            final_answer = str(msg.get("content") or "")
        for key in ("content", "result"):
            if key in msg:
                msg[key] = truncate(msg[key], 1500)
        execution_log.append({"timestamp": u.get("timestamp"), **msg})
    context = {
        "goal": task.get("name") if not task.get("description") else f"{task.get('name')}: {task.get('description')}",
        "plan": run.get("plan") or task.get("plan") or [],
        "execution_log": execution_log[-80:],
        "aggregated_results": truncate(aggregated, 12000) if aggregated is not None else None,
    }
    if checked := outcomes.summary(run.get("checks") or []):  # what code found really happened beats the log (#165)
        context["checked_outcome"] = checked
    data: Any = None
    try:
        data = await complete_json_object(app.llm,
            "fast",
            [
                {"role": "system", "content": RESULT_GENERATOR_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)},
            ],
            keys=("summary",),
        )
    except Exception as exc:
        log.warning("result generator failed for task %s: %s", task.get("id"), exc)
    if aggregated is not None:
        failed = sum(1 for r in aggregated if isinstance(r, dict) and "error" in r)
        fallback = f"{len(aggregated)} agents finished" + (f", {failed} with errors." if failed else ".")
    else:
        fallback = final_answer or "The task finished."
    result = normalize_result(data, fallback)

    # ground truth from the transcript beats what a small model remembers
    plugin_ids = {p.id for p in app.registry.plugins()}
    inner = {ask.PLUGIN_ID, continuity.PLUGIN_ID}  # the run's own helpers, not tools the user cares about
    tools_used = [t for t in result["tools_used"] if t in plugin_ids and t not in inner]
    for pid in (loop_result.tools_used if loop_result else []):
        if pid not in tools_used and pid not in inner:
            tools_used.append(pid)
    result["tools_used"] = tools_used
    known = {f["filename"] for f in result["files_created"]}
    for name in _written_files(loop_result.messages if loop_result else run.get("messages") or []):
        if name not in known:
            result["files_created"].append({"filename": name, "description": ""})
    return result
