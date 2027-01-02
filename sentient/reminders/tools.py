"""Tools for timers, reminders and alarms (#150, #359, repeating ones #706). Registered by ``ReminderService.start()``.

Quick commands (``sentient.agent.fastpath``) call these same tools without the model, so a timer set either way shows
the same in the chat and on the Activity timeline. Everything here stays inside Sentient (``internal``): it never
sends, buys or deletes anything.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool
from sentient.tools.rules import OUTSIDE_KEY

SET_NOW = "reminders_set"  # ``ToolContext.extra``: the ids set in this turn


def _service(ctx: ToolContext) -> Any:
    return getattr(ctx.extra.get("app"), "reminders", None)


def _where(ctx: ToolContext) -> dict:
    """Where it was set: the chat (none for an incognito chat, which is deleted when closed) and the surface."""
    quick = bool(ctx.extra.get("quick"))
    return {
        "session_id": None if ctx.incognito else ctx.session_id,
        "channel": ctx.channel,
        "language": str(ctx.extra.get("quick_language") or getattr(ctx.config.assistant, "language", "en") or "en"),
        "source": "quick" if quick else "chat",
        "outside": "" if quick else ctx.untrusted,  # the model may have taken the words from there (ADR 0018)
    }


def _plain(message: str) -> str:
    return " ".join(str(message or "").lower().split()).strip(" .!")


def _when_it_goes_off(item: dict, ctx: ToolContext) -> dict:
    shown = _shown(item, ctx)
    return {"id": item["id"], "message": item["message"], "when": shown.get("repeats") or shown["fire_at_local"]}


_FILLER = {
    "my", "the", "a", "an", "to", "about", "that", "me", "remind", "reminder", "reminders", "old", "for", "at", "on", "in", "and",
    "it", "is", "now", "of", "am", "pm", "take", "call", "go", "get", "every", "day", "daily",
}


def _replaced(waiting: list[dict], which: str, same: list[dict]) -> list[dict]:
    """The reminders the new one takes the place of, by id or by words ("my pills reminder"). None when the words fit
    reminders about different things: nothing is cancelled on a guess."""
    which = _plain(which)
    if not which or which in {"none", "no", "false"}:
        return []
    by_id = [r for r in waiting if r["id"] == which]
    if by_id:
        return by_id
    words = set(re.findall(r"\w+", which)) - _FILLER
    found = [r for r in waiting if words and words <= set(re.findall(r"\w+", _plain(r["message"])))] or same
    return found if len({_plain(r["message"]) for r in found}) == 1 else []


# "move my pills reminder to 9", but not "also at 2 pm" or "add another one"
_MOVES = re.compile(r"\b(?:move|change|shift|reschedule|postpone|push\s+(?:back|it)|put\s+off|update|instead\s+of)\b", re.I)
_ADDS = re.compile(r"\b(?:also|too|as\s+well|another|add|extra|second|keep)\b", re.I)


def _moved(waiting: list[dict], message: str, said: list[str] | None) -> list[dict]:
    """The reminder the user asked to move or change, when the model set the new one and forgot the old one (small
    models do, and then say it is cancelled). Only on the user's own words, and only when the words they, the new
    reminder and the old one share point at reminders about one thing."""
    text = str((said or [""])[-1])
    if not _MOVES.search(text) or _ADDS.search(text):
        return []
    shared = (set(re.findall(r"\w+", text.lower())) & set(re.findall(r"\w+", _plain(message)))) - _FILLER
    found = [r for r in waiting if shared & set(re.findall(r"\w+", _plain(r["message"])))]
    return found if len({_plain(r["message"]) for r in found}) == 1 else []


def _ask_how_often(old: dict, ctx: ToolContext) -> dict:
    """Moving a monthly reminder must not quietly leave one that goes off a single time."""
    rule = old["repeat"]
    how = ",".join(rule.get("days") or []).lower() or {"month": "monthly", "year": "yearly"}.get(rule.get("every"), "daily")
    return {"error": f'Nothing was changed. The reminder "{old["message"]}" repeats {_when_it_goes_off(old, ctx)["when"]}. Call '
                     f'set_reminder again with repeat="{how}" to move it, or with repeat="once" if only one time is meant.'}


def _marked(out: dict, items: list[dict]) -> dict:
    """``out``, marked as outside content when it repeats the words of a reminder that came from there (ADR 0018)."""
    source = next((i["outside"] for i in items if i.get("outside")), "")
    return {OUTSIDE_KEY: source, **out} if source else out


def _local_tz(ctx: ToolContext):
    from sentient.tasks.schedule import get_tz, user_timezone_name

    return get_tz(user_timezone_name(ctx.config.assistant.timezone))


def _shown(item: dict, ctx: ToolContext) -> dict:
    at = datetime.fromisoformat(item["fire_at"]).astimezone(_local_tz(ctx))
    left = max(0, int((at - datetime.now(at.tzinfo)).total_seconds())) if item["status"] == "scheduled" else 0
    shown = {**item, "fire_at_local": at.strftime("%Y-%m-%d %H:%M:%S"), "seconds_left": left}
    if item.get("repeat"):
        from sentient.agent import fastpath

        shown["repeats"] = fastpath.language(item.get("language")).repeat_text(item["repeat"])
        if item["status"] == "scheduled":
            shown["next_time"] = f"{at:%A} {at.day} {at:%B}, {at:%H:%M}"  # in words: a model misreads a date's weekday
    return shown


def _when(ctx: ToolContext, at: str, in_minutes: float, repeat: str) -> tuple[datetime, float | None, dict | None]:
    """``(when it goes off, a length "in 20 minutes", how it repeats)``. Raises ``ReminderError``."""
    from sentient.reminders.repeat import RepeatError, read
    from sentient.reminders.service import ReminderError

    tz = _local_tz(ctx)
    wish = " ".join(str(repeat or "").split())
    if wish.lower() in {"no", "none", "never", "once", "false", "null"}:
        wish = ""
    if wish:
        try:
            again, when = read(wish, at, datetime.now(tz))
        except RepeatError as exc:
            raise ReminderError(f"{exc} For any other rhythm use create_task_from_prompt.") from exc
        return when, None, again
    if in_minutes and in_minutes > 0:
        duration = float(in_minutes) * 60
        return datetime.now(UTC) + timedelta(seconds=duration), duration, None
    if not at:
        raise ReminderError("Say when: `at` (YYYY-MM-DD HH:MM) or `in_minutes`.")
    try:
        when = datetime.fromisoformat(at.strip().replace("Z", "+00:00").replace(" ", "T", 1))
    except ValueError:
        raise ReminderError(f"I couldn't read the time {at!r}: use YYYY-MM-DD HH:MM.") from None
    return when if when.tzinfo else when.replace(tzinfo=tz), None, None


@tool("set_timer", risk=Risk.write, internal=True)
async def set_timer(ctx: ToolContext, minutes: float = 0, seconds: int = 0, hours: float = 0, label: str = "") -> dict:
    """Start a countdown timer that notifies the user when it ends (1 second to 24 hours). `label` names it
    ("pasta"). For "remind me to ..." use set_reminder."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Timers are not available right now."}
    from sentient.reminders.service import ReminderError

    length = float(hours or 0) * 3600 + float(minutes or 0) * 60 + float(seconds or 0)
    try:
        item = await svc.add("timer", datetime.now(UTC) + timedelta(seconds=length), label=label, duration_s=length,
                             **_where(ctx))
    except ReminderError as exc:
        return {"error": str(exc)}
    return {"status": "success", "reminder": _shown(item, ctx)}


@tool("set_reminder", risk=Risk.write, internal=True)
async def set_reminder(
    ctx: ToolContext, message: str = "", at: str = "", in_minutes: float = 0, connector: str = "to", repeat: str = "",
    replaces: str = "",
) -> dict:
    """Remind the user with a notification at a time, once or again and again. Give `at` as a local date and time
    "YYYY-MM-DD HH:MM" (check current_datetime first) or `in_minutes` from now. `message` is what to remind about, in
    the user's words ("take my pills"). `repeat`: "" for once, else "daily", "weekdays", "weekends", named days
    ("monday, thursday"), "weekly", "monthly" or "yearly"; `at` is then just the times of the day ("08:00, 20:00"),
    with no date unless the user said from which day; only weekly, monthly and yearly need the first date and time.
    `replaces`: when the user moves or changes a reminder they have, its words ("take my pills"): the old one is then
    cancelled; else "". For work to do at that time (look something up, send something), or another rhythm ("every two
    hours"), use create_task_from_prompt instead."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Reminders are not available right now."}
    from sentient.reminders.service import ReminderError

    try:
        when, duration, again = _when(ctx, at, in_minutes, repeat)
        waiting = [r for r in await svc.list("scheduled", kind="reminder") if r["id"] not in ctx.extra.get(SET_NOW, ())]
        same = [r for r in waiting if _plain(message) and _plain(r["message"]) == _plain(message)]
        old = _replaced(waiting, replaces, same) or _moved(waiting, message, ctx.user_words)
        if again is None and (repeating := [r for r in old if r["repeat"]]):
            if _plain(repeat) != "once":
                return _marked(_ask_how_often(repeating[0], ctx), repeating)
            old = []  # "tomorrow at ten instead, only this once": the repeating one goes on
        item = await svc.add("reminder", when, message=message, connector=connector if message else "",
                             duration_s=duration, repeat=again, **_where(ctx))
    except ReminderError as exc:
        return {"error": str(exc)}
    ctx.extra.setdefault(SET_NOW, set()).add(item["id"])  # "at 9 and at 21" may take two calls: the second leaves the first on
    out = {"status": "success", "reminder": _shown(item, ctx)}
    if old:
        gone = [r for r in old if (await svc.cancel(r["id"]))[1]]
        out["replaced"] = [_when_it_goes_off(r, ctx) for r in gone]
    elif same and not ctx.extra.get("quick"):
        out["still_on"] = [_when_it_goes_off(r, ctx) for r in same[:5]]
        out["note"] = ("You have NOT cancelled the reminders in still_on: they say the same and go off too. Only if the user "
                       "asked to move or change them, call cancel_reminder for each.")
    return _marked(out, [*same, *old])


@tool("set_alarm", risk=Risk.write, internal=True)
async def set_alarm(ctx: ToolContext, at: str = "", in_minutes: float = 0, label: str = "", repeat: str = "") -> dict:
    """Set an alarm that rings on the desktop with a sound at a time. Give `at` as a local date and time
    "YYYY-MM-DD HH:MM" (check current_datetime first) or `in_minutes` from now. `label` names it ("gym").
    `repeat`: "" for once, else as for set_reminder ("daily", "weekdays", "monday, thursday"), with `at` just the time ("07:00"), no date. For a
    message at a time use set_reminder; for a countdown use set_timer."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Alarms are not available right now."}
    from sentient.reminders.service import ReminderError

    try:
        when, duration, again = _when(ctx, at, in_minutes, repeat)
        item = await svc.add("alarm", when, label=label, duration_s=duration, repeat=again, **_where(ctx))
    except ReminderError as exc:
        return {"error": str(exc)}
    return {"status": "success", "reminder": _shown(item, ctx)}


# the user's own reminders are not outside content; what a chat with outside content wrote into one is, per result
@tool("list_reminders", risk=Risk.read, untrusted_output=False)
async def list_reminders(ctx: ToolContext, kind: str = "any") -> dict:
    """The timers, reminders and alarms that have not gone off yet, soonest first, with the time left; `repeats` says how
    a repeating one repeats.
    `kind`: "timer", "reminder", "alarm" or "any"."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Reminders are not available right now."}
    items = await svc.list("scheduled", kind=kind if kind in {"timer", "reminder", "alarm"} else None)
    return _marked({"status": "success", "reminders": [_shown(i, ctx) for i in items]}, items)


@tool("cancel_reminder", risk=Risk.write, internal=True)
async def cancel_reminder(ctx: ToolContext, reminder_id: str) -> dict:
    """Cancel a timer, reminder or alarm that has not gone off yet, by its id from list_reminders. A repeating one ends."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Reminders are not available right now."}
    item, changed = await svc.cancel(reminder_id)
    if item is None:
        return {"error": f"There is no timer, reminder or alarm with id {reminder_id}."}
    if not changed:
        return {"error": "It already went off." if item["status"] == "fired" else "It was already cancelled."}
    return _marked({"status": "success", "reminder": _shown(item, ctx)}, [item])


@tool("stop_alarm", risk=Risk.write, internal=True)
async def stop_alarm(ctx: ToolContext, label: str = "") -> dict:
    """Stop the Sentient alarm that is ringing right now (one set with set_alarm). `label`: its name if the user said
    one ("gym"), else "". Not for a house alarm."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Alarms are not available right now."}
    # a tool with at least one argument: qwen3 on Ollama often says it will call an argument-free tool and then doesn't
    wanted = " ".join(str(label or "").lower().split())
    ringing = [r for r in await svc.ringing() if not wanted or wanted in str(r.get("label") or "").lower()]
    stopped = [item for r in ringing for item in await svc.stop(r["id"])]
    if not stopped:
        return {"error": f"No Sentient alarm{f' called {label}' if wanted else ''} is ringing right now."}
    return _marked({"status": "success", "stopped": [_shown(i, ctx) for i in stopped]}, stopped)


@tool("snooze_alarm", risk=Risk.write, internal=True)
async def snooze_alarm(ctx: ToolContext, minutes: float = 0) -> dict:
    """Snooze the Sentient alarm that is ringing right now: it stops and rings again `minutes` from now (0: the usual
    snooze length). Not for a house alarm."""
    svc = _service(ctx)
    if svc is None:
        return {"error": "Alarms are not available right now."}
    from sentient.reminders.service import ReminderError

    length = float(minutes or 0) or float(ctx.config.chat.alarm_snooze_minutes)
    try:
        done = await svc.snooze(length, source="quick" if ctx.extra.get("quick") else "chat")
    except ReminderError as exc:
        return {"error": str(exc)}
    if done is None:
        return {"error": "No Sentient alarm is ringing right now."}
    rang, new = done
    return _marked({"status": "success", "stopped": _shown(rang, ctx), "reminder": _shown(new, ctx)}, [rang])


class RemindersPlugin(ToolPlugin):
    id = "reminders"
    display_name = "Timers & reminders"
    description = "Countdown timers, and reminders and alarms, once or repeating, that notify you at the right time."
    category = "core"
    icon = "IconAlarm"
    selection_hint = ("timers, countdowns, alarms, wake me up, remind me at a time or in some minutes, once or every day, week or month, cancel or list "
                      "them, stop or snooze a ringing alarm")
    tools = [set_timer, set_reminder, set_alarm, list_reminders, cancel_reminder, stop_alarm, snooze_alarm]
