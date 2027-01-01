"""Task files and the template gallery (#184).

A task can be saved as a small JSON file (``<name>.task.json``) and opened on another computer. The file holds what the
task is (its name, instructions, schedule, plan and check script), never what it did or whom it belongs to: no runs,
notes, chat, model, browser profile, memory scope or delivery.

A file can come from anyone, so opening one is like adding a skill from outside (#146): the same safety rules read
every text in it, the user sees the report first, and the task waits for approval whatever the settings say. After
that it is treated like a task another app asked for (``mcp_tasks``): what it sends still asks.

The gallery's ready tasks are the files in ``templates/``. They are part of Sentient, so making one is the same as
typing its words into the task box.
"""

from __future__ import annotations

import json
import re
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from sentient.skills.lint import security_findings
from sentient.skills.loader import slugify
from sentient.skills.vet import SCANNER_VERSION, verdict_of
from sentient.tasks.schedule import calculate_next_run, get_tz, normalize_schedule, parse_run_at

VERSION = 1
KEY = "sentient_task"
SUFFIX = ".task.json"
MAX_BYTES = 256 * 1024
MAX_NAME = 200
MAX_TEXT = 20_000
MAX_STEPS = 40
INSTRUCTIONS = "Instructions"
SCRIPT = "Check script"
SUMMARY = {
    "high": "Sentient found signs that this task could act against you. We suggest you don't add it unless you trust "
            "where it came from.",
    "check": "Nothing clearly harmful, but read the notes below before you add it.",
    "clear": "The safety check found nothing to worry about.",
}
_SCHEDULE = {
    "once": ("type", "run_at", "catch_up"),
    "recurring": ("type", "frequency", "interval_minutes", "days", "time", "window", "catch_up"),
    "triggered": ("type", "source", "event", "filter"),
}
_BLANK = re.compile(r"\{([a-z_]+)\}")
TEMPLATES = Path(__file__).parent / "templates"


class TaskFileError(ValueError):
    """A plain sentence for the user."""


def _schedule_part(schedule: Any) -> dict | None:
    """The schedule without its time zone: 9 in the morning means the reader's morning."""
    if not isinstance(schedule, dict) or not isinstance(schedule.get("type"), str) or schedule["type"] not in _SCHEDULE:
        return None
    if schedule["type"] == "once" and not schedule.get("run_at"):
        return None
    return {k: schedule[k] for k in _SCHEDULE[schedule["type"]] if schedule.get(k) not in (None, "", {}, [])}


def export_task(task: dict, registry: Any, now: Any) -> dict:
    """``{filename, text}`` of a stored task. ``TaskFileError`` when the file couldn't be opened again: it is too long, or
    its check script does what one from outside may not."""
    if task.get("task_type") == "swarm":
        raise TaskFileError("Work shared by parallel agents runs once, so it can't be saved as a file.")
    out: dict[str, Any] = {KEY: VERSION, "name": task.get("name") or "Task", "instructions": task.get("description") or ""}
    if task.get("priority") not in (None, 1):
        out["priority"] = task["priority"]
    if (schedule := _schedule_part(task.get("schedule"))) is not None:
        if schedule["type"] == "once" and (when := parse_run_at(task["schedule"])) is not None:
            schedule["run_at"] = when.astimezone(get_tz(task["schedule"].get("timezone"))).replace(tzinfo=None).isoformat()
        out["schedule"] = schedule
    out["plan"] = [{"tool": s.get("tool") or "", "description": s.get("description") or ""} for s in task.get("plan") or []]
    script = task.get("script")
    if task.get("task_type") == "script" and isinstance(script, dict):
        out["script"] = {k: script.get(k) for k in ("code", "condition", "then")}
    text = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    try:
        read_task(text, registry, "UTC", now)
    except TaskFileError as exc:
        raise TaskFileError(f"Nobody could open this task from a file. {exc}") from exc
    return {"filename": (slugify(out["name"]) or "task") + SUFFIX, "text": text}


def _text(value: Any, what: str, limit: int, *, needed: bool = False) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise TaskFileError(f"The {what} in this file can't be read.")
    value = value.strip()
    if len(value) > limit:
        raise TaskFileError(f"The {what} in this file is too long.")
    if needed and not value:
        raise TaskFileError(f"This file has no {what}.")
    return value


def read_task(text: str, registry: Any, tz_name: str, now: Any) -> dict:
    """The task fields a file describes, checked and in Sentient's own shape. Unknown fields are left out."""
    from sentient.tasks.scripts import ScriptInvalid, normalize_script
    from sentient.tasks.service import normalize_plan

    if len(text.encode("utf-8", errors="replace")) > MAX_BYTES:
        raise TaskFileError("That file is too large to be a task.")
    try:
        data = json.loads(text.lstrip("\ufeff"))
        # half of a character ("\ud800") and an endless number (1e999) can't be stored or shown
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise TaskFileError("That isn't a task file.") from exc
    if not isinstance(data, dict) or KEY not in data:
        raise TaskFileError("That isn't a task file.")
    if data[KEY] != VERSION:
        raise TaskFileError("This task file was made by a newer Sentient. Update Sentient to open it.")
    steps = data.get("plan") or []
    if not isinstance(steps, list) or len(steps) > MAX_STEPS:
        raise TaskFileError("The plan in this file can't be read.")
    plan = normalize_plan([
        {"tool": _text(s.get("tool"), "plan", 100), "description": _text(s.get("description"), "plan", 4000)}
        for s in steps if isinstance(s, dict)
    ], registry)
    out: dict[str, Any] = {
        "name": " ".join(_text(data.get("name"), "name", MAX_NAME, needed=True).split()),
        "description": _text(data.get("instructions"), "text", MAX_TEXT, needed=True),
        "priority": data["priority"] if data.get("priority") in (0, 1, 2) and not isinstance(data["priority"], bool) else 1,
        "schedule": None,
        "plan": plan,
        "script": None,
    }
    if data.get("schedule") is not None:
        part = _schedule_part(data["schedule"])
        if part is None or not isinstance(part.get("filter", {}), dict):  # without its filter it would run for everything
            raise TaskFileError("The schedule in this file can't be read.")
        try:
            schedule = normalize_schedule(part, tz_name)
            if schedule["type"] == "recurring":
                if schedule["frequency"] != "interval":
                    schedule.pop("interval_minutes", None)
                calculate_next_run(schedule, now + timedelta(days=3650))  # fails when the next time is past the last year there is
            when = parse_run_at(schedule) if schedule["type"] == "once" else None
        except Exception as exc:  # anything can be in a file
            raise TaskFileError("The schedule in this file can't be read.") from exc
        if schedule["type"] == "once" and when is None:
            raise TaskFileError("The schedule in this file can't be read.")
        if when is None or when > now:
            out["schedule"] = schedule  # a day that has passed: the task runs once it is approved
    if data.get("script") is not None:
        try:
            script = normalize_script(data["script"], model_written=True)  # the rules for code a person didn't write here
        except (ScriptInvalid, SyntaxError, ValueError) as exc:
            raise TaskFileError(f"The check script in this file can't be used. {str(exc).rstrip('.')}.") from exc
        except (RecursionError, MemoryError) as exc:  # it could be read, but not followed
            raise TaskFileError("The check script in this file can't be used. It is nested too deeply.") from exc
        if (out["schedule"] or {}).get("type") not in {"recurring", "triggered"}:
            raise TaskFileError("This file has a check script but no schedule for it.")
        out["script"] = script
    return out


def vet_task(fields: dict, *, filename: str = "") -> dict:
    """The safety report, in the shape of a skill's (``skills/vet.py``)."""
    schedule = fields.get("schedule") or {}
    words = [fields["name"], fields["description"], *(s[k] for s in fields["plan"] for k in ("tool", "description"))]
    words.append(json.dumps(schedule, ensure_ascii=False))
    findings = [{**f, "file": INSTRUCTIONS} for f in security_findings("\n\n".join(words))]
    if fields.get("script"):
        findings += [{**f, "file": SCRIPT} for f in security_findings(fields["script"]["code"])]
        findings.append({"rule": "programs", "level": "warning", "file": SCRIPT,
                         "message": "It brings a small program that Sentient runs on its schedule without asking each "
                                    "time. Read the code before you approve the task."})
    verdict = verdict_of(findings)
    parts = [INSTRUCTIONS, *([SCRIPT] if fields.get("script") else [])]
    return {"verdict": verdict, "summary": SUMMARY[verdict], "findings": sorted(findings, key=lambda f: f["level"] != "error"),
            "files": parts, "programs": parts[1:], "hash": "", "scanner": SCANNER_VERSION, "source": "file",
            "origin": filename or None}


def apps_of(fields: dict, registry: Any, connected: set[str]) -> list[dict]:
    """The apps the task works with: ``[{id, name, connected}]``. ``connected`` is false for one Sentient doesn't have."""
    ids = [s["tool"] for s in fields["plan"]]
    if (fields.get("schedule") or {}).get("type") == "triggered":
        ids.insert(0, fields["schedule"]["source"])
    out = []
    for pid in dict.fromkeys(i for i in ids if i):
        plugin = registry.plugin(pid)
        if plugin is not None and getattr(plugin, "is_builtin", True):
            continue
        out.append({"id": pid, "name": getattr(plugin, "display_name", None) or pid, "connected": pid in connected})
    return out


# ---------------------------------------------------------------------------- the gallery
@lru_cache(maxsize=1)
def _bundled() -> tuple[dict, ...]:
    return tuple(json.loads(p.read_text(encoding="utf-8")) for p in sorted(TEMPLATES.glob("*.json")))


def blanks_in(prompt: str) -> list[str]:
    return list(dict.fromkeys(_BLANK.findall(prompt)))


def templates(registry: Any, connected: set[str]) -> list[dict]:
    """The ready tasks, each with the apps it needs."""
    out = []
    for t in sorted(_bundled(), key=lambda t: t["order"]):
        needs = [{"id": pid, "name": getattr(registry.plugin(pid), "display_name", None) or pid, "connected": pid in connected}
                 for pid in t.get("needs") or []]
        out.append({k: t[k] for k in ("id", "category", "icon", "title", "summary", "prompt")} | {"blanks": t.get("blanks") or [], "needs": needs})
    return out
