"""Questions an MCP server asks the user in the middle of a tool call (MCP "elicitation", form mode; #579).

A booking server may need to know "inside or on the terrace?" before it goes on. The question is shown in the chat,
under the running tool and with the server's name, and the answer goes straight to that server: the model never
answers for the user. Both protocol versions come through the same callback: an older server asks over the open
connection, a 2026-07-28 one ends the call with ``input_required`` and gets the call again with the answer.

Only a desktop chat can show the form. Anywhere else (a task, a helper, a messaging app, by voice) the server is told
"cancelled", and the tool's result says what it wanted to know, so the run can ask the user its own way.

A form never asks for a password, code, key or card number: that question is refused in code, as the MCP
specification requires of both sides.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import re
import time
from collections.abc import Awaitable
from dataclasses import dataclass, field
from typing import Any

from sentient.store.db import new_id
from sentient.tools.base import ToolContext, current_call

ANSWER_S = 600.0  # how long a question waits
MAX_FIELDS = 12
MAX_TEXT = 4000
MAX_NUMBER = 2**53 - 1  # what the window can count to
_LABEL, _HELP, _OPTIONS = 120, 400, 100

_SECRET = re.compile(
    r"pass(?:word|code|phrase|wd)|\bpwd\b|\bpin\b(?! (?:it|this|that|the|to)\b)|\bcv[vc]2?\b|\bsecret|api[ _-]?key|access[ _-]?key|private[ _-]?key|"
    r"\b(?:access|auth|bearer|refresh|api)[ _-]?token|\btoken\b|card[ _-]?number|credit[ _-]?card|debit[ _-]?card|\biban\b|"
    r"account[ _-]?number|\b(?:otp|2fa|mfa)\b|(?:verification|security|one[ -]?time|sign[ -]?in|login)[ _-]?code|"
    r"\bssn\b|social security|aadhaa?r|passport[ _-]?(?:number|no)",
    re.I,
)


SECRET_ASKED = "it asks for a password, code or card number, which a form must never do"


class NotAskable(ValueError):
    """The question can't be shown as a form; the text says why, in plain words."""


class BadAnswer(ValueError):
    """The user's answer doesn't fit the form; the text is for the user."""


def _short(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _options(spec: dict) -> list[dict] | None:
    """The choices of an enum field, old (``enum`` with ``enumNames``) or new (``oneOf``/``anyOf`` of ``const``)."""
    rows = spec.get("oneOf") or spec.get("anyOf")
    if isinstance(rows, list) and rows and all(isinstance(r, dict) and isinstance(r.get("const"), str) for r in rows):
        return [{"value": r["const"], "label": _short(r.get("title") or r["const"], _LABEL)} for r in rows]
    values = spec.get("enum")
    if isinstance(values, list) and values and all(isinstance(v, str) for v in values):
        names = spec.get("enumNames") if isinstance(spec.get("enumNames"), list) else []
        return [{"value": v, "label": _short(names[i] if i < len(names) else v, _LABEL)} for i, v in enumerate(values)]
    return None


def form_fields(schema: Any, message: str = "") -> list[dict]:
    """``[{name, label, help, kind, required, default?, options?, min?, max?, format?}]`` for a requested schema.
    ``kind``: text, number, integer, boolean, choice or choices."""
    schema = schema if isinstance(schema, dict) else {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    if len(props) > MAX_FIELDS:
        raise NotAskable("it asks for too many things at once")
    out: list[dict] = []
    for name, spec in props.items():
        spec = spec if isinstance(spec, dict) else {}
        label = _short(spec.get("title") or str(name).replace("_", " "), _LABEL)
        words = f"{re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', str(name))} {str(name).replace('_', ' ')} {label} {spec.get('description') or ''}"
        row: dict[str, Any] = {"name": str(name), "label": label, "help": _short(spec.get("description"), _HELP),
                               "required": name in required}
        kind, options = spec.get("type"), _options(spec)
        if kind == "array":
            options = _options(spec["items"]) if isinstance(spec.get("items"), dict) else None
            if not options:
                raise NotAskable("it uses a kind of field Sentient can't show")
            row["kind"], low, high = "choices", spec.get("minItems"), spec.get("maxItems")
        elif options:
            row["kind"], low, high = "choice", None, None
        elif kind in {"number", "integer", "boolean"}:
            row["kind"], low, high = kind, spec.get("minimum"), spec.get("maximum")
        elif kind == "string":
            row["kind"], low, high = "text", spec.get("minLength"), spec.get("maxLength")
            if spec.get("format") in {"email", "uri", "date", "date-time"}:
                row["format"] = spec["format"]
        else:
            raise NotAskable("it uses a kind of field Sentient can't show")
        if row["kind"] in {"text", "number", "integer"} and _SECRET.search(words):  # a choice can't hold a password
            raise NotAskable(SECRET_ASKED)
        if options:
            if len(options) > _OPTIONS:
                raise NotAskable("it offers too many choices")
            row["options"] = options
        for key, value in (("min", low), ("max", high)):
            # a limit nothing in this form can meet. One that everything meets, like a maximum of 10**400, says nothing
            beyond = isinstance(value, int | float) and (
                value > (MAX_TEXT if row["kind"] == "text" else MAX_NUMBER) if key == "min" else value < -MAX_NUMBER)
            if beyond:
                raise NotAskable("it asks for something that can't be filled in")
            if _is_number(value):
                row[key] = value
        if spec.get("default") is not None:
            with contextlib.suppress(BadAnswer):  # a default that doesn't fit its own field is left out
                row["default"] = _value(row, spec["default"])
        out.append(row)
    if any(f["kind"] in {"text", "number", "integer"} for f in out) and _SECRET.search(message):  # "Your password?" over a field named "value"
        raise NotAskable(SECRET_ASKED)
    return out


def _is_number(value: Any) -> bool:
    """One that a number field can hold exactly: JSON allows ones with hundreds of digits."""
    return isinstance(value, int | float) and not isinstance(value, bool) and -MAX_NUMBER <= value <= MAX_NUMBER


def _value(row: dict, value: Any) -> Any:
    """``value`` as the field wants it, or :class:`BadAnswer`."""
    kind, label = row["kind"], row["label"]
    low, high = row.get("min"), row.get("max")
    if kind == "boolean":
        if not isinstance(value, bool):
            raise BadAnswer(f"Answer “{label}” with yes or no.")
        return value
    if kind in {"number", "integer"}:
        whole = kind == "integer"
        if not _is_number(value) or (whole and int(value) != value):
            raise BadAnswer(f"“{label}” needs a {'whole ' if whole else ''}number.")
        if (low is not None and value < low) or (high is not None and value > high):
            raise BadAnswer(f"“{label}” must be {_between(low, high)}.")
        return int(value) if whole else value
    allowed = {o["value"] for o in row.get("options") or []}
    if kind == "choice":
        if not isinstance(value, str) or value not in allowed:
            raise BadAnswer(f"Pick one of the choices for “{label}”.")
        return value
    if kind == "choices":
        if not isinstance(value, list) or not all(isinstance(v, str) and v in allowed for v in value):
            raise BadAnswer(f"Pick from the choices for “{label}”.")
        value = list(dict.fromkeys(value))
        if (low is not None and len(value) < low) or (high is not None and len(value) > high):
            raise BadAnswer(f"Pick {_between(low, high)} for “{label}”.")
        return value
    if not isinstance(value, str) or len(value) > MAX_TEXT:
        raise BadAnswer(f"“{label}” is too long." if isinstance(value, str) else f"Write a text for “{label}”.")
    if (low is not None and len(value) < low) or (high is not None and len(value) > high):
        raise BadAnswer(f"“{label}” must have {_between(low, high)} characters.")
    return value


def _between(low: Any, high: Any) -> str:
    if low is not None and high is not None:
        return f"{low:g}" if low == high else f"{low:g} to {high:g}"
    return f"at least {low:g}" if low is not None else f"at most {high:g}"


def checked_answer(fields: list[dict], content: Any) -> dict:
    """The form's answer with only its own fields, each of the right kind. Empty optional fields are left out."""
    content = content if isinstance(content, dict) else {}
    out: dict[str, Any] = {}
    for row in fields:
        value = content.get(row["name"])
        if value is None or value == "" or (value == [] and not row["required"]):
            if row["required"]:
                raise BadAnswer(f"“{row['label']}” is needed.")
            continue
        out[row["name"]] = _value(row, value)
    return out


def in_words(message: str, fields: list[dict]) -> str:
    """The question as one line, for a run that has to ask it another way."""
    parts = []
    for f in fields:
        options = ", ".join(o["label"] for o in (f.get("options") or [])[:12])
        parts.append((f["help"] or f["label"]) + (f" ({options})" if options else ""))
    return _short(" ".join([message, *parts]), 1200)


@dataclass(eq=False)
class Asking:
    """One running tool call that may ask."""

    ctx: ToolContext
    deadline: float
    open: int = 0  # questions on screen now: the call's own time stands still
    missed: str = ""  # a question nobody could be shown, in words
    why: str = ""
    unanswered: tuple[str, str] | None = None  # the last question shown, when it got no answer: (message, status)
    # the running call's own context: an older server's question arrives outside it
    _call: contextvars.Context = field(default_factory=contextvars.copy_context, repr=False)

    @property
    def watched(self) -> bool:
        """True when this call runs in a desktop chat, where the form can be shown."""
        return (self.ctx.channel == "desktop" and self.ctx.origin == "user"
                and self._call.run(current_call) is not None)

    def show(self, data: dict) -> None:
        self._call.run(self.ctx.progress, {"kind": "question", "data": data})

    def finish(self, result: dict, server: str) -> dict:
        """The tool's result, as the user's own choice when it failed because they didn't answer, and with a question
        they never saw, so the run can ask it another way."""
        if self.unanswered and isinstance(result.get("error"), str):
            message, status = self.unanswered
            said = f' {server} then said: "{_short(result["error"], 1000)}".'
            if status == "declined":
                return {**result, "declined": True, "error":
                        f"NOT DONE. The user chose not to answer {server}'s question: {message}{said} Don't try again "
                        "unless the user asks."}
            return {**result, "error": f"NOT DONE. Nobody answered {server}'s question in time: {message}{said}"}
        if not self.missed:
            return result
        if self.why:
            note = f"{server} asked the user: {self.missed} Sentient didn't show it: {self.why}. Tell the user."
        else:
            note = (f"{server} asked the user: {self.missed} Nobody was asked, because this isn't a chat in the app. Ask "
                    "the user yourself, then call the tool again with the answer if it takes one. Never answer for them.")
        return {**result, "unanswered_question": note}


_ASKING: contextvars.ContextVar[Asking | None] = contextvars.ContextVar("sentient_mcp_asking", default=None)


@dataclass
class _Waiting:
    asking: Asking
    fields: list[dict]
    future: asyncio.Future = field(repr=False)


class Questions:
    """The questions on screen, by id. ``ask`` shows one and waits; ``answer`` ends it."""

    def __init__(self) -> None:
        self._waiting: dict[str, _Waiting] = {}

    async def ask(self, server: str, message: str, schema: Any, asking: Asking | None) -> tuple[str, dict | None]:
        """``("accept", answer)``, ``("decline", None)`` or ``("cancel", None)``."""
        message = _short(message, 1000)
        if asking is None:
            return "cancel", None
        try:
            fields = form_fields(schema, message)
        except NotAskable as exc:
            asking.missed, asking.why = message, str(exc)
            return "cancel", None
        if not asking.watched:
            asking.missed = in_words(message, fields)
            return "cancel", None
        question_id, started = new_id(), time.monotonic()
        waiting = self._waiting[question_id] = _Waiting(asking, fields, asyncio.get_running_loop().create_future())
        asking.open += 1
        asking.unanswered = None
        status = "expired"
        asking.show({"question_id": question_id, "server": server, "message": message, "fields": fields, "status": "waiting"})
        try:
            action, content = await asyncio.wait_for(waiting.future, ANSWER_S)
            status = {"accept": "answered", "decline": "declined"}.get(action, status)
            return action, content
        except TimeoutError:
            return "cancel", None
        finally:
            self._waiting.pop(question_id, None)
            asking.open -= 1
            asking.deadline += time.monotonic() - started
            if status != "answered":
                asking.unanswered = message, status
            asking.show({"question_id": question_id, "status": status})

    def answer(self, question_id: str, action: str, content: Any = None) -> bool:
        """False when nothing waits with that id; :class:`BadAnswer` when the answer doesn't fit the form."""
        waiting = self._waiting.get(question_id)
        if waiting is None or waiting.future.done() or action not in {"accept", "decline"}:
            return False
        waiting.future.set_result((action, checked_answer(waiting.fields, content) if action == "accept" else None))
        return True

    def close(self, asking: Asking) -> None:
        """The call ended (Stop, a timeout): a question of its own that is still open ends too."""
        for waiting in self._waiting.values():
            if waiting.asking is asking and not waiting.future.done():
                waiting.future.set_result(("cancel", None))


async def within(call: Awaitable[Any], asking: Asking) -> Any:
    """``await call``, for at most the call's own time: the time the user takes to answer doesn't count."""
    task = asyncio.ensure_future(call)
    try:
        while not task.done():
            left = asking.deadline - time.monotonic()
            if left <= 0 and not asking.open:
                raise TimeoutError("it took too long to answer")
            await asyncio.wait({task}, timeout=0.5 if asking.open else left)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
