"""``ask_user``: a running task pauses with one question and carries on with the answer.

The tool only records the question in the slot the executor puts in ``ctx.extra``; the
executor then stops the loop after that round (no model call while waiting), stores the
transcript and the question on the run (status ``waiting_for_user``), and the answer
later replaces the tool's placeholder result before the run resumes. Offered only inside
task runs: the plugin is ``scoped``, so chat, subagents and the planner never see it.

The same pause carries a held call (ADR 0018): a run that read outside content and then tries to send something
asks "OK to ...?" instead. "Yes, go ahead" marks that exact call approved in the transcript and the executor runs
it, once, when the run continues; any other answer fails the run.

A call held by an "ask" rule (#139) pauses the same way, as an approval request: the options say how wide a yes is
("Allow once", "Allow for this task", "Allow for 1 hour", "Always allow", "Deny"; ``sentient.agent.grants``). Both
kinds of held call carry ``expires_at`` (``tools.approvals.task_request_minutes``): a late answer can't approve them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from sentient.agent import grants as grant_rules
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool

ASK_TOOL = "ask_user"
PLUGIN_ID = "task_questions"
STATE_KEY = "ask_user"  # ctx.extra slot the executor provides for one run
MAX_OPTIONS = 6
MAX_OPTION_CHARS = 80
MAX_QUESTION_CHARS = 1000
MAX_ANSWER_CHARS = 4000
MAX_QUESTIONS_PER_RUN = 5

WAITING_NOTE = "Your question was sent to the user. This task is paused until they answer."
CANCELLED_NOTE = "The user cancelled this run instead of answering. Stop here."
# a held call whose task was paused while it waited, then Sentient restarted (#304): asked again when resumed
PAUSED_CALL_NOTE = (
    "The task was paused before the user answered, so this call was not made. "
    "If it is still needed, make the same call again and the user will be asked."
)

# a call held because the run read outside content (ADR 0018)
GO_AHEAD = "Yes, go ahead"
DONT = "No, stop the task"
DECLINED_STOP = "You said no, so the task stopped without doing that step."
APPROVED_KEY = "approved_by_user"  # set on the held call's tool message by the engine only, never by a model or tool
# what the held call's result says while it runs: if Sentient stops in the middle, this is what the run sees later
INTERRUPTED_NOTE = (
    "The user said yes, but Sentient stopped while doing this, so it is not known whether it went through. "
    "Don't do it again; tell the user to check."
)


# a held call the user said yes to in a run that ended before the call started: a retry doesn't take the yes over (#575)
UNUSED_YES_NOTE = "This call was not made. If it is still needed, make the same call again and the user will be asked."


def clean_options(raw: Any) -> list[str]:
    """Up to ``MAX_OPTIONS`` short, distinct, non-empty choices."""
    out: list[str] = []
    for item in raw if isinstance(raw, list) else []:
        text = " ".join(str(item or "").split())[:MAX_OPTION_CHARS].strip()
        if text and text.lower() not in {o.lower() for o in out}:
            out.append(text)
    return out[:MAX_OPTIONS]


def answer_content(answer: str) -> str:
    """The tool message the model reads once the user answered."""
    return json.dumps(
        {"answer": answer, "note": "This is the user's answer to your question. Continue the task with it."},
        ensure_ascii=False,
    )


def cancelled_content() -> str:
    return json.dumps({"error": CANCELLED_NOTE}, ensure_ascii=False)


def paused_content() -> str:
    return json.dumps({"error": PAUSED_CALL_NOTE}, ensure_ascii=False)


def count_questions(messages: list[dict] | None) -> int:
    """How many times this run already called ask_user."""
    n = 0
    for m in messages or []:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        for tc in calls if isinstance(calls, list) else []:
            if isinstance(tc, dict) and (tc.get("function") or {}).get("name", tc.get("name")) == ASK_TOOL:
                n += 1
    return n


def last_call_id(messages: list[dict]) -> str:
    """The id of the most recent ask_user tool result (fallback when the tool could not see its call id)."""
    for m in reversed(messages):
        if m.get("role") == "tool" and m.get("name") == ASK_TOOL and m.get("tool_call_id"):
            return str(m["tool_call_id"])
    return ""


def fill_result(messages: list[dict], call_id: str | None, content: str) -> list[dict]:
    """Replace the placeholder result of the ask_user call ``call_id`` with ``content``.

    Without a matching tool message (an old or damaged checkpoint) the answer is added as a
    user message, so the model still sees it.
    """
    out: list[dict] = []
    found = False
    for m in messages or []:
        if call_id and m.get("role") == "tool" and m.get("tool_call_id") == call_id:
            m = {**m, "content": content}
            found = True
        out.append(m)
    if not found:
        try:
            data = json.loads(content)
            text = data.get("answer") or data.get("error") or content
        except (TypeError, ValueError, AttributeError):
            text = content
        out.append({"role": "user", "content": f"Reply to your question: {text}"})
    return out


EXPIRED_STOP = "Nobody answered the approval request in time, so the task stopped without doing that step."
EXPIRED_LATE = (
    "This approval request expired, so it can't be approved now. Open the task and choose Retry to run it again."
)


def _expiry(minutes: int, now: datetime | None = None) -> str:
    return ((now or datetime.now(UTC)) + timedelta(minutes=max(1, int(minutes)))).isoformat()


def expired(pending: dict, now: datetime | None = None) -> bool:
    """True when a held call's approval request (``expires_at``) is past its time."""
    raw = pending.get("expires_at") if isinstance(pending, dict) else None
    if not raw:
        return False
    try:
        at = datetime.fromisoformat(str(raw))
    except ValueError:
        return True  # unreadable: fail closed, never approve late
    at = at if at.tzinfo else at.replace(tzinfo=UTC)
    return at <= (now or datetime.now(UTC))


def untrusted_pending(needs_ok: dict, minutes: int = 240) -> dict:
    """The ``pending_question`` of a run holding a call because it read outside content (``LoopResult.needs_ok``)."""
    return {
        "question": str(needs_ok.get("question") or "")[:MAX_QUESTION_CHARS],
        "options": [GO_AHEAD, DONT],
        "tool_call_id": str(needs_ok.get("call_id") or ""),
        "untrusted_call": True,
        "stop_error": DECLINED_STOP,
        "expires_at": _expiry(minutes),
    }


def approval_pending(needs_ok: dict, minutes: int = 240, grant_minutes: int = 60) -> dict:
    """The ``pending_question`` of a run holding a call for an "ask" rule (#139): an approval request whose options
    say how wide the yes is."""
    offered = [c for c in needs_ok.get("choices") or [] if c in grant_rules.DECISIONS] or [
        grant_rules.ALLOW, grant_rules.DENY,
    ]
    return {
        "question": str(needs_ok.get("question") or "")[:MAX_QUESTION_CHARS],
        "options": [grant_rules.decision_label(c, grant_minutes) for c in offered],
        "tool_call_id": str(needs_ok.get("call_id") or ""),
        "approval": {
            "tool": str(needs_ok.get("tool") or ""),
            "risk": str(needs_ok.get("risk") or "write"),
            "label": str(needs_ok.get("label") or needs_ok.get("tool") or ""),
            "choices": offered,
            "grant_minutes": int(grant_minutes),
        },
        "stop_error": DECLINED_STOP,
        "expires_at": _expiry(minutes),
    }


def held_pending(needs_ok: dict, approvals_config: Any) -> dict:
    """``approval_pending`` or ``untrusted_pending`` for the call a run held (``LoopResult.needs_ok``), with a
    preview of what it would send when there is one (#142)."""
    minutes = int(getattr(approvals_config, "task_request_minutes", 240))
    if needs_ok.get("approval"):
        pending = approval_pending(needs_ok, minutes, int(getattr(approvals_config, "grant_minutes", 60)))
    else:
        pending = untrusted_pending(needs_ok, minutes)
    if isinstance(needs_ok.get("preview"), dict):
        pending["preview"] = needs_ok["preview"]
    return pending


def approves(answer: str) -> bool:
    """Only a clear yes runs the held call: "Yes, go ahead" or "yes" (any case, final ``.``/``!`` ignored)."""
    return " ".join(str(answer or "").split()).strip(" .!").lower() in {"yes", GO_AHEAD.lower()}


def approve_call(messages: list[dict], call_id: str | None) -> list[dict]:
    """Mark the held call ``call_id`` approved; the executor runs it when the run continues (``take_approved``)."""
    out: list[dict] = []
    for m in messages or []:
        if call_id and m.get("role") == "tool" and m.get("tool_call_id") == call_id:
            m = {**m, "content": json.dumps({"error": INTERRUPTED_NOTE}), APPROVED_KEY: True}
        out.append(m)
    return out


def take_approved(messages: list[dict]) -> tuple[list[dict], dict | None] | None:
    """``(transcript without the mark, {id, name, arguments})`` for the approved held call, or None when there is
    none. The mark is removed so the call never runs twice; the call is None when the transcript lost it."""
    marked = next((m for m in messages or [] if m.get("role") == "tool" and m.get(APPROVED_KEY)), None)
    if marked is None:
        return None
    call_id = marked.get("tool_call_id")
    out = [{k: v for k, v in m.items() if k != APPROVED_KEY} if m is marked else m for m in messages]
    for m in out:
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        for tc in calls if isinstance(calls, list) else []:
            fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
            if not fn.get("name") or tc.get("id") != call_id:
                continue
            args = fn.get("arguments")
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                args = None
            return out, {"id": call_id, "name": fn["name"], "arguments": args if isinstance(args, dict) else {}}
    return out, None


@tool(ASK_TOOL, risk=Risk.write, internal=True)
async def ask_user(ctx: ToolContext, question: str, options: list[str] | None = None) -> dict:
    """Ask the user one question and pause this task until they answer. Use it only when you truly
    cannot continue without the user's choice (for example, which of two flights to book). Never use it
    to confirm risky actions; the app handles that. Give `options` (2 to 6 short choices) when there are
    clear choices. The user's answer comes back as the result of this call."""
    state = ctx.extra.get(STATE_KEY)
    if not isinstance(state, dict):
        return {"error": "ask_user only works inside a running task."}
    if state.get("question"):
        return {"error": "You already asked a question. Wait for that answer before asking another."}
    if int(state.get("asked") or 0) >= MAX_QUESTIONS_PER_RUN:
        return {"error": "You have asked enough questions in this run. Make a sensible choice and continue."}
    text = str(question or "").strip()[:MAX_QUESTION_CHARS]
    if not text:
        return {"error": "The question is empty. Call ask_user again with the question to ask."}
    state.update(question=text, options=clean_options(options), tool_call_id=ctx.call_id or "")
    return {"status": "waiting_for_user", "note": WAITING_NOTE}


class TaskQuestionsPlugin(ToolPlugin):
    id = PLUGIN_ID
    display_name = "Questions for you"
    description = "Lets a running task pause and ask you a question."
    category = "core"
    icon = "IconMessageQuestion"
    scoped = True
    tools = [ask_user]
