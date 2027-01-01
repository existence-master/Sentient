"""Proactivity: watches connected apps and runs the v2 proactive pipeline, learning from
approve/dismiss feedback.

OWNER: EVOLUTION AGENT (proactivity, evolution, skills).

New items arrive two ways (docs/API.md section 16):
    - timer polling: ``app.integrations.poll_source`` for every watched source whose change feed
      is not active; the items it returns are processed here (their ``source.items`` bus event with
      ``origin: "poll"`` is ignored so nothing is processed twice)
    - push: ``source.items`` bus events with ``origin`` ``feed`` (Gmail history, Calendar sync
      tokens, IMAP IDLE) or ``webhook``
Triggered tasks are no longer fired from here: the tasks package consumes ``source.items`` itself.

Per new item (gmail ``new_email`` / gcalendar ``new_event`` / webhook call):
    1. skip items that already produced a suggestion, and webhooks a triggered task handles
    2. v2 ``event_pre_filter`` heuristics
    3. formulate search queries (fast)
    4. gather context, the "cognitive scratchpad": memory recall, past-conversation summaries,
       related tasks, what the user model knows, and a short read-only agent step over connected
       apps (v2 unified search)
    5. proactive reasoner (v2 prompt + JSON schema)
    6. drop near-duplicates of suggestions still open; standardize the type (v2)
    7. learned threshold ``base - 0.05 * score`` clamped to [0.40, 0.95] (v2)
    8. when to speak up (``timing.decide``, #574): now, kept for the next brief (``held``), or not at all (``dropped``)
    9. quiet hours (deferred, delivered afterwards) -> ``app.notify("proactive", ...)``
A calendar change that touches today skips 3 to 6: code writes that suggestion itself.
Suggestions nobody acted on expire (``suggestion_ttl_hours``; calendar ones when the event starts).

Integration contract used (guarded so this works before it exists):
``await app.integrations.is_connected(source) -> bool``,
``await app.integrations.poll_source(source, since: str) -> list[dict]`` and
``app.integrations.feed_active(source) -> bool`` (sync or async).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import re
import sqlite3
from collections.abc import Collection, Mapping
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from sentient.agent.loop import LoopResult

try:  # raised by the integrations package when a service call fails (after recording poll_state.last_error)
    from sentient.integrations.base import IntegrationError
except ImportError:  # pragma: no cover

    class IntegrationError(Exception):  # type: ignore[no-redef]
        pass

from sentient.integrations import redact
from sentient.llm.provider import parse_json_loose
from sentient.memory import act_until
from sentient.proactivity import errands, followups, prompts, timing
from sentient.proactivity.brief import BriefPlugin, DailyBrief
from sentient.proactivity.prefilter import (
    event_pre_filter,
    event_start,
    event_summary,
    extract_query_text,
    in_quiet_hours,
)
from sentient.services import Service, cancel_tasks
from sentient.store.db import new_id
from sentient.tools.base import Risk
from sentient.tools.builtin.time_tool import resolve_tz

log = logging.getLogger(__name__)

SOURCE_EVENTS = {"gmail": "new_email", "gcalendar": "new_event", "email_imap": "new_email"}
EMAIL_SOURCES = {"gmail", "email_imap"}
PUSH_ORIGINS = {"feed", "webhook"}
SOURCE_LABELS = {"gmail": "Gmail", "gcalendar": "Calendar", "email_imap": "Email", "heartbeat": "Check-in", "webhook": "Webhook"}
DEFAULT_TYPE = "custom_proactive_action"
LIVE_SEARCH_MAX_CHARS = 4000  # longest look-up summary handed to the reasoner
CONTEXT_EXCLUDED_PLUGINS = {"memory", "skills", "files", "core", BriefPlugin.id}
ATTENTION_STATUSES = {"approval_pending", "clarification_pending", "waiting_for_user", "error", "completed_with_errors"}
INACTIVE_TASK_STATUSES = {"archived", "cancelled", "declined", "completed"}
OPEN_STATUSES = ("pending", "deferred", "held")
UNSEEN_STATUSES = ("dropped", "replaced")  # never shown, or superseded: they don't count as suggestions made
HELD_MAX_DAYS = 7                 # a suggestion no brief showed in this long is out of date
REPEAT_DAYS = 14                  # a suggestion passed on this recently makes the next one like it wait
BRIEF_RUN_MAX = timedelta(hours=1)  # a brief still running after this long is stuck
SOON = timedelta(hours=12)        # a change to something this near is told now, also when it is already tomorrow
DISMISSED_ENOUGH = 3              # versions of one thing dismissed until the next is treated like anything else
CHANGE_TYPE = "calendar_change"
SERIES_CHANGE_TYPE = "calendar_series_change"
COMEBACK_TYPE = "dismissed_item_changed"
CODE_TYPES = {CHANGE_TYPE, COMEBACK_TYPE, *errands.TYPES}  # only code gives these: they decide when something is told
CALENDAR_GROUP_WINDOW = timedelta(minutes=5)  # organizer/burst calendar changes within this window group together
HEARTBEAT_TTL_HOURS = 12
DUPLICATE_SIMILARITY = 0.8
FOLLOWUP_SOURCES = ("gmail", "email_imap")  # email accounts follow-ups can read; followups.sources picks among them
FOLLOWUP_LOCAL_TIME = time(8, 0)  # the daily follow-up check runs from this local time on
FOLLOWUP_MAX_CANDIDATES = 10      # threads per check that reach the model
FOLLOWUP_SCAN_THREADS = 40        # recent threads read per mail account per check
FOLLOWUP_META = "proactivity.followups_last_run"
FOLLOWUP_SEEN_SOURCE = "followups"


class SuggestionError(Exception):
    """Raised by ``act_on_suggestion``; ``status`` is the HTTP status the route returns."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


def _to_utc_iso(value: Any) -> str | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return _iso(dt)


_INSTANCE_SLOT_RE = re.compile(r"^.+_(\d{8})(?:T(\d{6})Z)?$")


def _slot_from_instance_id(item_id: Any) -> str | None:
    """Extract the original occurrence slot from a Google instance id like ``<series>_20270104T100000Z`` or ``<series>_20270104``."""
    if not isinstance(item_id, str):
        return None
    m = _INSTANCE_SLOT_RE.match(item_id)
    if not m:
        return None
    day, clock = m.group(1), m.group(2)
    try:
        if clock is None:
            return f"date:{date.fromisoformat(f'{day[:4]}-{day[4:6]}-{day[6:8]}').isoformat()}"
        dt = datetime.strptime(f"{day}T{clock}", "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
        return _iso(dt)
    except ValueError:
        return None


def _event_slot_key(value: Any, tz: Any = UTC) -> str | None:
    """Canonical slot key for matching a repeating series occurrence against an exception's ``original_start``."""
    if isinstance(value, dict):
        value = value.get("dateTime") or value.get("date")
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return f"date:{text}"
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    return _iso(dt)


def _trim_item(item: dict, max_body: int = 3000) -> dict:
    out = {}
    for k, v in item.items():
        if v in (None, "", [], {}):
            continue
        if isinstance(v, str) and len(v) > max_body:
            v = v[:max_body] + " [...]"
        out[k] = v
    return out


def source_kind(source: str) -> str:
    """Item shape of a source: IMAP email uses the gmail item shape and filters."""
    return "gmail" if source in EMAIL_SOURCES else source


def similar(a: str, b: str) -> bool:
    """Word-set overlap: 'Draft a reply to Jane' vs 'Draft reply to Jane' counts as the same suggestion. Of two that
    start alike and then name something in quotes, only the names count: a refund for "Lamp" isn't one for "Chair"."""
    qa, qb = a.split('"'), b.split('"')
    if len(qa) > 2 and len(qb) > 2 and qa[0].strip() and qa[0] == qb[0]:
        a, b = qa[1], qb[1]
    ta, tb = set(re.findall(r"[a-z0-9]+", a.lower())), set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return False
    return len(ta & tb) / len(ta | tb) >= DUPLICATE_SIMILARITY


def quoted(text: Any, limit: int) -> str:
    """Somebody else's words inside a sentence of ours: one line, in quotes it can't close itself."""
    return '"' + re.sub(r'["\u201c\u201d]', "'", " ".join(str(text or "").split()))[:limit] + '"'


def part_of_day(local: datetime) -> str:
    h = local.hour
    if 5 <= h < 12:
        return "morning"
    if 12 <= h < 17:
        return "afternoon"
    if 17 <= h < 22:
        return "evening"
    return "night"


class ProactiveEngine(Service):
    name = "proactivity"
    model_kind = "suggestions"
    pause_on_stop = True  # Stop everything pauses polls, heartbeats and follow-ups until resume

    def __init__(self, app):
        super().__init__(app)
        self._poll_lock = asyncio.Lock()  # one pipeline at a time: polls and pushed items share the model
        self._followup_lock = asyncio.Lock()
        self._acting: set[str] = set()  # suggestions being approved or dismissed right now
        self._background: set[asyncio.Task] = set()
        self.brief = DailyBrief(self)
        self.held_lock = asyncio.Lock()  # one at a time: a brief showing held suggestions, or the check on them
        # group_key -> (recorded_at, bucket_updated_at, items, suggestion_id_or_None, used_model)
        self._recent_cal_groups: dict[str, tuple[datetime, datetime | None, list[dict], str | None, bool]] = {}
        self._model_calls = 0

    @property
    def cfg(self):
        return self.app.config.proactivity

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if not any(p.id == BriefPlugin.id for p in self.app.registry.plugins()):
            self.app.registry.register(BriefPlugin())
        if not self.app.enable_background:
            return
        self._loops.append(asyncio.create_task(self._listen(), name="proactivity:bus"))
        # one light ticker so interval/heartbeat/enabled changes in Settings apply without a restart
        self.run_every(60, self._tick, name="tick", initial_delay=45)

    async def stop(self) -> None:
        for t in list(self._background):
            t.cancel()
        await super().stop()

    async def halt(self) -> int:
        return await super().halt() + await cancel_tasks(self._background)

    async def _listen(self) -> None:
        async with self.app.bus.subscribe() as q:
            while True:
                event = await q.get()
                data = event.get("data")
                if event.get("type") != "source.items" or not isinstance(data, dict):
                    continue
                if str(data.get("origin") or "").lower() not in PUSH_ORIGINS or self.app.stopped:
                    continue
                task = asyncio.create_task(self.on_source_items(data), name="proactivity:items")
                self._background.add(task)
                task.add_done_callback(self._background.discard)

    async def _tick(self) -> None:
        now = datetime.now(UTC)
        # polling also feeds triggered tasks (poll_source publishes source.items), so it runs while either consumer exists
        consumers = self.cfg.enabled or hasattr(self.app.tasks, "handle_event")
        if consumers and await self._due("proactivity.poll_last_run", timedelta(minutes=self.cfg.poll_interval_minutes), now):
            await self.poll_all()
        if self.cfg.enabled and self.cfg.heartbeat_minutes > 0 and await self._due(
            "proactivity.heartbeat_last_run", timedelta(minutes=self.cfg.heartbeat_minutes), now
        ):
            await self.heartbeat()
        if self.cfg.enabled and self.cfg.followups.enabled and await self._followups_due(now):
            await self.run_followups(now=now)
        if self.cfg.enabled:
            await self.check_held(now)
            await self.flush_deferred()
        await self.expire_stale(now)
        await self.brief.expire(now)

    async def _due(self, key: str, every: timedelta, now: datetime) -> bool:
        raw = await self.app.store.get_meta(key)
        last = datetime.fromisoformat(raw) if raw else None
        if last is not None and now - last < every:
            return False
        await self.app.store.set_meta(key, now.isoformat())
        return True

    # ------------------------------------------------------------------ integrations (guarded)
    async def _is_connected(self, source: str) -> bool:
        integ = self.app.integrations
        if not hasattr(integ, "is_connected"):
            return False
        try:
            return bool(await _maybe_await(integ.is_connected(source)))
        except Exception as exc:
            log.debug("is_connected(%s) failed: %s", source, exc)
            return False

    async def _feed_active(self, source: str) -> bool:
        # TODO(integrations): expose `feed_active(source: str) -> bool` (sync or async) on IntegrationManager:
        # True while a change feed (Gmail history, Calendar sync token, IMAP IDLE) delivers source.items for
        # `source`. Until it exists every watched source is timer-polled.
        fn = getattr(self.app.integrations, "feed_active", None)
        if not callable(fn):
            return False
        try:
            return bool(await _maybe_await(fn(source)))
        except Exception as exc:
            log.debug("feed_active(%s) failed: %s", source, exc)
            return False

    async def _user_email(self, source: str) -> str | None:
        integ = self.app.integrations
        for getter in ("integration", "get_integration", "get"):
            if not hasattr(integ, getter):
                continue
            with contextlib.suppress(Exception):
                info = await _maybe_await(getattr(integ, getter)(source))
                label = info.get("account_label") if isinstance(info, dict) else getattr(info, "account_label", None)
                if label and "@" in str(label):
                    return str(label)
        return None

    async def _set_source(self, source: str, **fields: Any) -> None:
        store = self.app.store
        await store.execute(
            "INSERT INTO proactive_sources(source, updated_at) VALUES(?, ?) ON CONFLICT(source) DO NOTHING",
            (source, _iso(datetime.now(UTC))),
        )
        if fields:
            cols = ", ".join(f"{k} = ?" for k in fields)
            await store.execute(
                f"UPDATE proactive_sources SET {cols}, updated_at = ? WHERE source = ?",
                [*fields.values(), _iso(datetime.now(UTC)), source],
            )

    # ------------------------------------------------------------------ polling
    async def poll_all(self, *, force: bool = False) -> int:
        """Poll every watched, connected source once. Returns the number of new items.

        Sources whose change feed is active are skipped (their items arrive as ``source.items``)
        unless ``force`` (the "check now" button)."""
        async with self._poll_lock:
            events = 0
            integ = self.app.integrations
            for source in self.cfg.sources:
                started = datetime.now(UTC)
                connected = await self._is_connected(source)
                await self._set_source(source, connected=int(connected))
                if not connected or not hasattr(integ, "poll_source"):
                    continue
                if not force and await self._feed_active(source):
                    continue
                row = await self.app.store.fetchone(
                    "SELECT last_success_at FROM proactive_sources WHERE source = ?", (source,)
                )
                since = (
                    datetime.fromisoformat(row["last_success_at"])
                    if row and row["last_success_at"]
                    else started - timedelta(hours=self.cfg.first_poll_lookback_hours)
                )
                try:
                    items = await _maybe_await(integ.poll_source(source, _iso(since))) or []
                except IntegrationError as exc:
                    error = await self._integration_error(source, exc)
                    log.warning("polling %s failed: %s", source, error)
                    await self._set_source(source, last_poll_at=_iso(started), last_error=error[:500])
                    continue
                except Exception as exc:  # never let one source take the poll loop down
                    log.exception("polling %s crashed", source)
                    await self._set_source(
                        source, last_poll_at=_iso(started), last_error=f"{type(exc).__name__}: {exc}"[:500]
                    )
                    continue
                await self._set_source(source, last_poll_at=_iso(started), last_success_at=_iso(started), last_error=None)
                events += await self._process_batch(source, list(items))
            return events

    async def on_source_items(self, data: dict) -> int:
        """Consume one ``source.items`` event. Only ``feed`` and ``webhook`` origins are processed here:
        ``poll`` items come back from ``poll_source`` inside ``poll_all``. Returns the number of new items."""
        origin = str(data.get("origin") or "").strip().lower()
        if origin not in PUSH_ORIGINS:
            return 0
        source = str(data.get("source") or "").strip().lower()
        items = data.get("items")
        if not source or not isinstance(items, list):
            return 0
        if source == "webhook" or origin == "webhook":
            if not self.cfg.webhook_suggestions:
                return 0
        elif source not in self.cfg.sources:
            return 0
        event_type = str(data.get("event") or SOURCE_EVENTS.get(source, "new_item"))
        async with self._poll_lock:
            return await self._process_batch(source, items, event_type=event_type)

    async def _process_batch(
        self, source: str, items: list[dict], *, event_type: str | None = None, now: datetime | None = None
    ) -> int:
        """Mark items seen and run the pipeline, grouping burst calendar changes together (#601)."""
        now = now or datetime.now(UTC)
        fresh: list[tuple[dict, str]] = []
        if source == "gcalendar":
            for item in items:
                if isinstance(item, dict) and item.get("id") and item.get("own_change"):
                    # The user did this themselves: keep the stored copy right and withdraw older suggestions.
                    try:
                        await self._mark_seen(source, item, "cancelled_event")
                        await self._withdraw_own_change(source, item, now)
                    except Exception:  # the others still have to be handled: they won't come again
                        log.exception("couldn't note the user's own change to %s item %s", source, item.get("id"))
            items = [i for i in items if not (isinstance(i, dict) and i.get("own_change"))]
        for item in items[: self.cfg.max_items_per_poll]:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            item_ev = event_type or str(item.get("_event") or SOURCE_EVENTS.get(source, "new_item"))
            try:
                if not await self._mark_seen(source, item, item_ev):
                    continue
            except Exception:  # the ones noted before it still have to be handled: they won't come again
                log.exception("couldn't note %s item %s as seen", source, item.get("id"))
                continue
            fresh.append((item, item_ev))
        if not fresh:
            return 0
        if source != "gcalendar" or not self.cfg.enabled or self.app.stopped:
            for item, item_ev in fresh:
                await self.handle_item(source, item, event_type=item_ev, now=now)
            return len(fresh)

        urgent_changes: list[tuple[dict, str]] = []
        grouped_changes: list[tuple[dict, str]] = []
        others: list[tuple[dict, str]] = []
        for item, item_ev in fresh:
            is_change = (
                bool(item.get("changed_from"))
                or timing.is_cancelled(item)
                or item_ev in {"updated_event", "cancelled_event"}
            )
            if not is_change:
                others.append((item, item_ev))
            elif self._change_today(item, now) is not None:
                # Leave changes affecting today/soon on their own so they keep exact times and 0 model calls.
                urgent_changes.append((item, item_ev))
            else:
                grouped_changes.append((item, item_ev))

        for item, item_ev in (*others, *urgent_changes):
            await self.handle_item(source, item, event_type=item_ev, now=now)

        self._prune_recent_cal_groups(now)
        # a repeating meeting that came before its dates is in its organizer's group: they go there too
        homes = {
            f"series:{it['id']}": key for key, (_, _, items, _, _) in self._recent_cal_groups.items()
            for it in items if it.get("recurrence")
        }
        for group_key, bucket_updated, group in self._group_calendar_changes(
            grouped_changes, self._recent_cal_groups, homes
        ):
            try:
                is_series = bool(group_key and group_key.startswith("series:"))
                recent = (
                    await self._open_recent_cal_group(group_key, now, bucket_updated, is_series=is_series)
                    if group_key else None
                )
                if recent is not None and all(timing.is_cancelled(it) for it, _ in group):
                    await self._leave_calendar_group(source, [it for it, _ in group], recent, group_key, now)
                elif recent is not None:
                    prev_updated, prev_items, prev_sid, prev_used_model = recent
                    merged = self._merge_group_items(prev_items, [it for it, _ in group])
                    await self.process_calendar_group(
                        source, merged, now=now, group_key=group_key,
                        bucket_updated=prev_updated or bucket_updated,
                        replace_sid=prev_sid, skip_model=prev_sid is not None or prev_used_model,
                    )
                elif len(group) >= 2:
                    await self.process_calendar_group(
                        source, [it for it, _ in group], now=now, group_key=group_key, bucket_updated=bucket_updated
                    )
                else:
                    item, item_ev = group[0]
                    calls_before = self._model_calls
                    rec = await self.handle_item(source, item, event_type=item_ev, now=now)
                    if group_key:
                        self._recent_cal_groups[group_key] = (
                            now, bucket_updated, [item], rec["id"] if rec is not None else None,
                            self._model_calls > calls_before,
                        )
            except Exception:
                log.exception("proactive pipeline failed for %s calendar group %s", source, group_key)
        return len(fresh)

    async def _leave_calendar_group(
        self, source: str, cancelled: list[dict],
        recent: tuple[datetime | None, list[dict], str | None, bool], group_key: str, now: datetime,
    ) -> None:
        """Nothing but cancellations of a later day came, and those say nothing (docs/API.md): the group's suggestion goes
        on about the changes that are left, without another alert."""
        updated, items, sid, used_model = recent
        gone = {str(it["id"]) for it in cancelled}
        left = [it for it in items if str(it["id"]) not in gone]
        still = [it for it in left if not timing.is_cancelled(it)]
        if sid is not None and still and len(left) < len(items):
            row = await self.app.store.fetchone("SELECT status FROM proactive_suggestions WHERE id = ?", (sid,))
            await self.process_calendar_group(
                source, left, now=now, group_key=group_key, bucket_updated=updated, replace_sid=sid, skip_model=True,
                quietly=row is None or row["status"] != "deferred",  # one that waits for the morning wasn't told yet
            )
        else:
            self._recent_cal_groups[group_key] = (now, updated, left, sid if still else None, used_model)
        for item in cancelled:
            await self._replace_older(None, source, str(item["id"]), now)

    async def _withdraw_own_change(self, source: str, item: dict, now: datetime) -> None:
        """Take a meeting the user cancelled out of older suggestions; a group keeps its other meetings (#642)."""
        item_id = str(item["id"])
        if self.cfg.enabled and not self.app.stopped:
            for key, entry in list(self._recent_cal_groups.items()):
                if all(str(it.get("id")) != item_id for it in entry[2]):
                    continue
                recent = await self._open_recent_cal_group(key, now, None, is_series=True)
                if recent is not None:
                    await self._leave_calendar_group(source, [item], recent, key, now)
                    return
        await self._replace_older(None, source, item_id, now)

    def _prune_recent_cal_groups(self, now: datetime) -> None:
        cutoff = now - CALENDAR_GROUP_WINDOW
        stale = [k for k, (ts, _, _, _, _) in self._recent_cal_groups.items() if ts < cutoff]
        for k in stale:
            self._recent_cal_groups.pop(k, None)

    async def _open_recent_cal_group(
        self, group_key: str, now: datetime, bucket_updated: datetime | None, *, is_series: bool
    ) -> tuple[datetime | None, list[dict], str | None, bool] | None:
        entry = self._recent_cal_groups.get(group_key)
        if entry is None:
            return None
        ts, prev_updated, prev_items, sid, used_model = entry
        if now - ts > CALENDAR_GROUP_WINDOW:
            self._recent_cal_groups.pop(group_key, None)
            return None
        if (
            not is_series
            and prev_updated is not None
            and bucket_updated is not None
            and abs(bucket_updated - prev_updated) > CALENDAR_GROUP_WINDOW
        ):
            return None
        if sid is not None:
            row = await self.app.store.fetchone(
                "SELECT status FROM proactive_suggestions WHERE id = ?", (sid,)
            )
            if row is None or row["status"] not in OPEN_STATUSES:
                self._recent_cal_groups.pop(group_key, None)
                return None
        return prev_updated, prev_items, sid, used_model

    @staticmethod
    def _merge_group_items(prev_items: list[dict], new_items: list[dict]) -> list[dict]:
        by_id: dict[str, dict] = {}
        for it in (*prev_items, *new_items):
            by_id[str(it["id"])] = it
        return list(by_id.values())

    @staticmethod
    def _group_calendar_changes(
        changes: list[tuple[dict, str]], recent: Collection[str] = (), homes: Mapping[str, str] | None = None,
    ) -> list[tuple[str | None, datetime | None, list[tuple[dict, str]]]]:
        """Group calendar changes by series, or by same organizer within ``CALENDAR_GROUP_WINDOW``. A repeating meeting
        itself joins the group of its own dates when some changed too, now or a moment ago (``recent`` group keys).
        ``homes``: the group a series is in already, when that isn't its own."""
        series = {*recent, *(f"series:{sid}" for item, _ in changes if (sid := timing.calendar_series_id(item)))}
        buckets: list[tuple[str | None, datetime | None, list[tuple[dict, str]]]] = []
        for item, item_ev in changes:
            own = f"series:{item.get('id')}"
            key = own if item.get("recurrence") and own in series else timing.calendar_group_key(item)
            key = (homes or {}).get(key, key)
            updated = timing.parse_time(item.get("updated"))
            is_series = bool(key and key.startswith("series:"))
            placed = False
            if key is not None:
                for idx, (bkey, btime, bitems) in enumerate(buckets):
                    if bkey != key:
                        continue
                    if is_series or btime is None or updated is None or abs(updated - btime) <= CALENDAR_GROUP_WINDOW:
                        bitems.append((item, item_ev))
                        if btime is None and updated is not None:
                            buckets[idx] = (bkey, updated, bitems)
                        placed = True
                        break
            if not placed:
                buckets.append((key, updated, [(item, item_ev)]))
        return buckets

    async def _integration_error(self, source: str, exc: Exception) -> str:
        """Prefer the message the integrations package recorded in its poll state."""
        integ = self.app.integrations
        if hasattr(integ, "poll_state"):
            with contextlib.suppress(Exception):
                state = await _maybe_await(integ.poll_state(source))
                if isinstance(state, dict) and state.get("last_error"):
                    return str(state["last_error"])
        return str(exc) or type(exc).__name__

    async def _mark_seen(self, source: str, item: dict, event_type: str | None = None) -> bool:
        cur = await self.app.store.execute(
            "INSERT OR IGNORE INTO proactive_seen(source, item_id, event_type, item, starts_at, seen_at) VALUES(?,?,?,?,?,?)",
            (
                source, str(item["id"]), event_type or SOURCE_EVENTS.get(source, "new_item"),
                json.dumps(_trim_item(item, 1500), default=str),
                _to_utc_iso(event_start(item)) if source == "gcalendar" else None,
                _iso(datetime.now(UTC)),
            ),
        )
        if cur.rowcount > 0:
            await self.app.store.execute(
                "UPDATE proactive_sources SET items_seen = items_seen + 1 WHERE source = ?", (source,)
            )
            return True
        return source == "gcalendar" and await self._event_changed(item)

    async def _event_changed(self, item: dict) -> bool:
        """A calendar event seen before counts as new again when its name, time or place changed (#574). What it was
        before goes into ``changed_from``."""
        store = self.app.store
        row = await store.fetchone(
            "SELECT item FROM proactive_seen WHERE source = 'gcalendar' AND item_id = ?", (str(item["id"]),)
        )
        try:
            old = json.loads(row["item"]) if row and row["item"] else None
        except ValueError:
            old = None
        if not isinstance(old, dict):
            return False
        if timing.fingerprint(old, "gcalendar") == timing.fingerprint(item, "gcalendar"):
            if (
                old.get("start") != item.get("start")
                or old.get("end") != item.get("end")
                or bool(old.get("declined")) != bool(item.get("declined"))
            ):
                await store.execute(
                    "UPDATE proactive_seen SET item = ?, starts_at = ?, seen_at = ?"
                    " WHERE source = 'gcalendar' AND item_id = ?",
                    (json.dumps(_trim_item(item, 1500), default=str), _to_utc_iso(event_start(item)),
                     _iso(datetime.now(UTC)), str(item["id"])),
                )
            return False
        if timing.is_cancelled(old) and timing.is_cancelled(item):
            return False
        # Pre-upgrade compatibility: a stored repeating event without `recurrence` gaining it alone is not a change.
        if not old.get("recurrence") and item.get("recurrence") and not timing.is_cancelled(item):
            without_rec = {
                **item, "recurrence": None,
                "start": item.get("series_start") or item.get("start"),
                "end": item.get("series_end") or item.get("end"),
            }
            if timing.fingerprint(old, "gcalendar") in {
                timing.fingerprint(without_rec, "gcalendar"),
                timing.fingerprint({**item, "recurrence": None}, "gcalendar"),
            }:
                await store.execute(
                    "UPDATE proactive_seen SET item = ?, starts_at = ?, seen_at = ?"
                    " WHERE source = 'gcalendar' AND item_id = ?",
                    (json.dumps(_trim_item(item, 1500), default=str), _to_utc_iso(event_start(item)),
                     _iso(datetime.now(UTC)), str(item["id"])),
                )
                return False
        if timing.is_cancelled(item):  # Google may send no more than its id
            item.update({k: v for k, v in old.items() if k != "status" and not item.get(k)})
        await store.execute(
            "UPDATE proactive_seen SET item = ?, starts_at = ?, event_type = ?, seen_at = ?"
            " WHERE source = 'gcalendar' AND item_id = ?",
            (json.dumps(_trim_item(item, 1500), default=str), _to_utc_iso(event_start(item)),
             "cancelled_event" if timing.is_cancelled(item) else "updated_event", _iso(datetime.now(UTC)), str(item["id"])),
        )
        changed_from = {k: old.get(k) for k in ("summary", "start", "end", "location")}
        for extra in ("series_start", "series_end", "recurrence"):
            if old.get(extra) is not None:
                changed_from[extra] = old.get(extra)
        item["changed_from"] = changed_from
        return True

    async def handle_item(
        self, source: str, item: dict, *, event_type: str | None = None, now: datetime | None = None
    ) -> dict | None:
        """Run the suggestion pipeline for one new item (triggered tasks are the tasks package's job)."""
        if not self.cfg.enabled or self.app.stopped:
            return None
        event_type = event_type or SOURCE_EVENTS.get(source, "new_item")
        try:
            if source == "webhook" and await self._hook_has_task(event_type):
                log.info("webhook %s is handled by a triggered task: no suggestion", event_type)
                return None
            mailbox = getattr(getattr(self.app, "tasks", None), "inbox", None)
            if mailbox is not None and source in ("gmail", "email_imap") and mailbox.addressed(item):
                log.info("%s item %s went to the Sentient address: tasks by email handle it", source, item.get("id"))
                return None
            return await self.process_event(source, event_type, item, now=now)
        except Exception:
            log.exception("proactive pipeline failed for %s item %s", source, item.get("id"))
            return None

    async def poll_now(self) -> dict:
        """The "Check now" button: poll every source, and start a follow-up check in the background."""
        if self.app.stopped:
            return {"ok": True, "events": 0}  # Stop everything: nothing is checked until resume
        events = await self.poll_all(force=True)
        if self.cfg.enabled and self.cfg.followups.enabled and not self._followup_lock.locked() and not self.app.stopped:
            task = asyncio.create_task(self.run_followups(), name="proactivity:followups")
            self._background.add(task)
            task.add_done_callback(self._background.discard)
        return {"ok": True, "events": events}

    async def _hook_has_task(self, hook_id: str) -> bool:
        for t in await self._task_list():
            schedule = t.get("schedule") or {}
            if not isinstance(schedule, dict) or schedule.get("type") != "triggered":
                continue
            if t.get("enabled") is False or t.get("status") in INACTIVE_TASK_STATUSES:
                continue
            if str(schedule.get("source") or "").lower() == "webhook" and str(schedule.get("event") or "") in {"", hook_id}:
                return True
        return False

    # ------------------------------------------------------------------ pipeline
    @staticmethod
    def _event_label(source: str, event_type: str, item: dict) -> str:
        if source == "webhook":
            return f"call to the webhook '{item.get('name') or event_type}'"
        return f"{source} {event_type}"

    async def _already_suggested(self, source: str, item_id: str) -> bool:
        row = await self.app.store.fetchone(
            "SELECT 1 AS x FROM proactive_suggestions WHERE source = ? AND item_id = ? AND status != 'dropped' LIMIT 1",
            (source, item_id),
        )
        return row is not None

    def _calendar_group_summary(self, items: list[dict], now: datetime) -> str:
        """Compact summary for a group of calendar changes, naming the meetings and times."""
        tz = resolve_tz(self.app.config.assistant.timezone)
        n = len(items)
        titles = list(dict.fromkeys(" ".join(str(i.get("summary") or "").split()) for i in items if i.get("summary")))
        all_cancelled = all(timing.is_cancelled(i) for i in items)
        all_moved = all(
            not timing.is_cancelled(i) and bool(i.get("changed_from")) and timing.moved(i)
            for i in items
        )
        starts = [dt for i in items if (dt := timing.parse_time(i.get("start"), tz)) is not None]
        events = f", {n} events" if n > 1 else ""
        if len(titles) == 1:
            label = quoted(titles[0], 80)
            if all_cancelled:
                return f"{label} cancelled{events}"
            if all_moved and starts:
                days = {dt.astimezone(tz).strftime("%A") for dt in starts}
                if len(days) == 1:
                    return f"{label} moved to {next(iter(days))}{'s' if n > 1 else ''}{events}"
                return f"{label} moved{events}"
            return f"{label} changed{events}"

        def _named(ev: dict) -> str:
            t = quoted(ev.get("summary") or "Untitled event", 40)
            dt = timing.parse_time(ev.get("start"), tz)
            return f"{t} ({timing.when(dt, now, tz, lasting=True)})" if dt is not None else t

        verb = "cancelled" if all_cancelled else ("moved" if all_moved else "changed")
        if len(items) <= 3:
            names = [_named(i) for i in items]
            joined = " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))
            return f"{joined} {verb}"
        shown = ", ".join(_named(i) for i in items[:2])
        return f"{shown} and {n - 2} other events {verb}"

    @staticmethod
    def _group_event_details(items: list[dict]) -> list[dict]:
        return [
            {
                "id": str(i.get("id") or ""),
                "summary": i.get("summary"),
                "start": i.get("start"),
                "end": i.get("end"),
                "status": i.get("status"),
                "changed_from": i.get("changed_from"),
            }
            for i in items
        ]

    async def process_calendar_group(
        self, source: str, items: list[dict], *, now: datetime | None = None,
        group_key: str | None = None, bucket_updated: datetime | None = None,
        replace_sid: str | None = None, skip_model: bool = False, quietly: bool = False,
    ) -> dict | None:
        """Process a group of related calendar changes into one suggestion and at most two model calls (#601).
        ``quietly``: it only brings one the user has up to date."""
        now = now or datetime.now(UTC)
        user_email = await self._user_email(source)
        kept: list[dict] = []
        for item in items:
            cancelled = timing.is_cancelled(item)
            if not event_pre_filter({**item, "status": "confirmed"} if cancelled else item, "gcalendar", user_email):
                await self._replace_older(None, source, str(item.get("id")), now)
                continue
            kept.append(item)
        if not kept:
            return None
        # Later-day cancellations say nothing (docs/API.md): withdraw older open suggestions for them and stop.
        if all(timing.is_cancelled(i) for i in kept):
            for item in kept:
                await self._replace_older(None, source, str(item.get("id")), now)
            return None
        if len(kept) == 1 and not replace_sid:
            ev = "cancelled_event" if timing.is_cancelled(kept[0]) else "updated_event"
            calls_before = self._model_calls
            rec = await self.process_event(source, ev, kept[0], now=now)
            if group_key:
                self._recent_cal_groups[group_key] = (
                    now, bucket_updated, kept, rec["id"] if rec is not None else None, self._model_calls > calls_before
                )
            return rec

        tz = resolve_tz(self.app.config.assistant.timezone)
        upcoming = sorted(
            [(dt, i) for i in kept if (dt := timing.parse_time(i.get("start"), tz)) is not None and dt >= now],
            key=lambda pair: pair[0],
        )
        rep = upcoming[0][1] if upcoming else kept[0]
        summary_line = self._calendar_group_summary(kept, now)
        event_type = "updated_event"
        member_ids = [str(i["id"]) for i in kept if i.get("id")]
        event_details = self._group_event_details(kept)
        group_item = {
            **rep,
            "summary": summary_line,
            "changed_from": rep.get("changed_from") or {"count": len(kept)},
            "grouped_count": len(kept),
            "grouped_events": event_details[:10],
            "_member_ids": member_ids,
        }

        fallback_result = {
            "actionable": True,
            "confidence_score": 1.0,
            "suggestion_description": f"{summary_line}. Check your schedule for clashes?",
            "reasoning": "Multiple related calendar events changed together.",
            "suggestion_action_details": {
                "action_type": "check_calendar_clashes",
                "summary": summary_line,
                "count": len(kept),
                "events": event_details,
                "instructions": (
                    "These calendar events changed together. Review the schedule around the new times, note any "
                    "clashes or affected plans, and report back. Do not move or change anything."
                ),
            },
        }

        stype = SERIES_CHANGE_TYPE
        if skip_model:
            result = fallback_result
            scratchpad = None
        else:
            queries = {"event_context": summary_line[:500]}
            scratchpad = await self.gather_context(source, event_type, group_item, queries, include_live=False)
            about = await self._user_model_context(summary_line)
            if about:
                scratchpad["about_the_user"] = about
            scratchpad["user_preferences"] = await self.preference_scores()
            scratchpad["suggestions_already_made"] = await self._recent_descriptions(now)
            scratchpad["trigger_event"] = {
                "event_type": source, "event": event_type, "event_data": _trim_item(group_item),
            }
            scratchpad["current_time_utc"] = _iso(now)
            scratchpad["user"] = self._user_block(now)
            result = await self.run_reasoner(scratchpad)
            threshold = self.threshold_for((await self.preference_scores()).get(stype, 0))
            try:
                conf = float(result.get("confidence_score") or 0.0) if isinstance(result, dict) else 0.0
            except (TypeError, ValueError):
                conf = 0.0
            has_one = (
                isinstance(result, dict)
                and bool(result.get("actionable"))
                and bool(result.get("suggestion_description"))
                and conf >= threshold
            )
            if has_one:
                details = result.get("suggestion_action_details")
                details = dict(details) if isinstance(details, dict) else {"action_type": stype}
                details.setdefault("events", event_details)
                details.setdefault("count", len(kept))
                result = {**result, "suggestion_action_details": details}
            else:
                result = fallback_result

        replacing = {replace_sid} if replace_sid else None
        record = await self.handle_reasoner_result(
            result, source=source, event_type=event_type, item=group_item, context=scratchpad, now=now, stype=stype,
            replacing=replacing, quietly=quietly,
        )
        if record is not None:
            new_sid = record["id"]
            for item in kept:
                await self._replace_older(new_sid, source, str(item.get("id")), now)
            if replace_sid and replace_sid != new_sid:
                prev_row = await self.app.store.fetchone(
                    "SELECT id, notification_id FROM proactive_suggestions WHERE id = ? AND status IN ('pending', 'deferred', 'held')",
                    (replace_sid,),
                )
                if prev_row is not None:
                    await self._replace([prev_row], now)
            if group_key:
                self._recent_cal_groups[group_key] = (now, bucket_updated, kept, new_sid, True)
        return record

    async def process_event(self, source: str, event_type: str, item: dict, *, now: datetime | None = None) -> dict | None:
        """Run the whole proactive pipeline for one item. Returns the suggestion record, or None."""
        now = now or datetime.now(UTC)
        kind = source_kind(source)
        if source in EMAIL_SOURCES and redact.enabled(self.app):
            # the mail plugins already hide one-time codes and sign-in links; this keeps any other path safe too
            item = redact.hide_email_secrets(dict(item))
        cancelled = kind == "gcalendar" and timing.is_cancelled(item)
        changed = cancelled or (kind == "gcalendar" and bool(item.get("changed_from")))
        if item.get("id") and not changed and await self._already_suggested(source, str(item["id"])):
            log.info("%s item %s already produced a suggestion", source, item.get("id"))
            return None
        user_email = await self._user_email(source)
        found = errands.detect(item, kind, user_email) if self.cfg.errands and not cancelled else []
        # a cancelled event is judged as the event it was
        wanted = event_pre_filter({**item, "status": "confirmed"} if cancelled else item, kind, user_email)
        if not wanted and not found:
            log.info("proactive pre-filter discarded %s item %s", source, item.get("id"))
            if changed:
                await self._replace_older(None, source, str(item.get("id")), now)
            return None
        if changed and wanted and (result := self._change_today(item, now)) is not None:
            return await self.handle_reasoner_result(
                result, source=source, event_type="cancelled_event" if cancelled else "updated_event", item=item, now=now,
                stype=CHANGE_TYPE,
            )
        if cancelled:  # another day: only what was suggested about it is out of date now
            await self._replace_older(None, source, str(item.get("id")), now)
            return None
        if found and (result := await self._errand(found, source, kind, item, now)) is not None:
            due = errands.due_at(result, now, resolve_tz(self.app.config.assistant.timezone))
            record = await self.handle_reasoner_result(
                result, source=source, event_type=event_type, item=item if kind == "gcalendar" else {**item, "due": due},
                now=now, stype=result["suggestion_action_details"]["action_type"],
            )
            if record is None and changed and timing.moved(item):  # the old card names, or waits for, the old time
                await self._replace_older(None, source, str(item.get("id")), now)
            return record  # a kind the user keeps turning down isn't offered again in the general model's words
        if not wanted:  # let through only because it could have been an errand
            if changed:
                await self._replace_older(None, source, str(item.get("id")), now)
            return None
        queries = await self.formulate_queries(source, event_type, item)
        scratchpad = await self.gather_context(source, event_type, item, queries)
        about = await self._user_model_context(f"{event_summary(item, kind)} {' '.join(queries.values())}")
        if about:
            scratchpad["about_the_user"] = about
        scratchpad["user_preferences"] = await self.preference_scores()
        dismissed = await self._dismissed_versions(source, item, now)
        leave_out = {r["description"] for r in dismissed} | await self._superseded(source, item, changed)
        scratchpad["suggestions_already_made"] = [d for d in await self._recent_descriptions(now) if d not in leave_out]
        trigger = {"event_type": source, "event": event_type, "event_data": _trim_item(item)}
        if dismissed:
            trigger["changed"] = prompts.CHANGED_NOTE
        if source == "webhook":
            trigger["note"] = prompts.WEBHOOK_NOTE.format(name=item.get("name") or event_type)
        scratchpad["trigger_event"] = trigger
        scratchpad["current_time_utc"] = _iso(now)
        scratchpad["user"] = self._user_block(now)
        result = await self.run_reasoner(scratchpad)
        stype = None
        has_one = isinstance(result, dict) and result.get("actionable") and result.get("suggestion_description")
        if dismissed and not has_one and dismissed[0]["suggestion_type"] != COMEBACK_TYPE:
            # code found the change, so the model can't keep it away; once, or every reply in a busy thread would do it
            result, stype = self._comeback(event_summary(item, kind)), COMEBACK_TYPE
        record = await self.handle_reasoner_result(
            result, source=source, event_type=event_type, item=item, context=scratchpad, now=now, stype=stype,
            came_back=bool(dismissed),
        )
        if record is None and changed and timing.moved(item):  # what was suggested names, or waits for, the old time
            await self._replace_older(None, source, str(item.get("id")), now)
        return record

    async def _errand(self, found: list[errands.Errand], source: str, kind: str, item: dict, now: datetime) -> dict | None:
        """A ready-made errand (#158) in this item, as a reasoner result. None when it holds none after all."""
        tz = resolve_tz(self.app.config.assistant.timezone)
        if kind == "gcalendar":
            return errands.check_in_for_event(item, now, tz, quoted)
        try:
            raw = await self.app.llm.complete_json(
                "fast", errands.ask_messages(item, found, self.app.config.assistant.user_name, now, tz)
            )
        except Exception as exc:
            log.warning("errand check failed: %s", exc)
            return None
        answer = errands.parse_answer(raw, item, found, now, tz)
        log.info("%s item %s: errand check says %s", source, item.get("id"), answer.errand.type_name if answer else "none")
        return errands.suggestion_for(answer, item, source, quoted) if answer else None

    @staticmethod
    def _comeback(about: str) -> dict:
        """The suggestion for a dismissed item that really changed when the model had none."""
        return {
            "actionable": True, "confidence_score": 1.0,
            "suggestion_description": f'{quoted(about, 100)} has changed since you dismissed it. Take another look?',
            "reasoning": "You dismissed an earlier version of this, and it has really changed since.",
            "suggestion_action_details": {
                "action_type": "review_changed_item",
                "instructions": "Read the new version, say what changed and what it needs from the user. Do not send or change anything.",
            },
        }

    def _user_block(self, now: datetime) -> dict:
        a = self.app.config.assistant
        tz = resolve_tz(a.timezone)
        local = now.astimezone(tz)
        return {
            "name": a.user_name or None,
            "timezone": str(tz),
            "local_time": local.strftime("%A %Y-%m-%d %H:%M"),
            "time_of_day": part_of_day(local),
            "location": a.location or None,
        }

    async def _user_model_context(self, text: str) -> str | None:
        """What the user model knows that matters here (docs/API.md section 15); None when unavailable."""
        fn = getattr(getattr(self.app, "user_model", None), "context_for", None)
        if not callable(fn):
            return None
        try:
            out = await _maybe_await(fn(text[:1000]))
        except Exception as exc:
            log.debug("user model context failed: %s", exc)
            return None
        return str(out).strip()[:1500] if isinstance(out, str) and out.strip() else None

    async def _recent_descriptions(self, now: datetime, *, statuses: tuple[str, ...] | None = None, limit: int = 10) -> list[str]:
        sql = f"SELECT description FROM proactive_suggestions WHERE created_at >= ? AND status NOT IN ({','.join('?' * len(UNSEEN_STATUSES))})"
        params: list[Any] = [_iso(now - timedelta(hours=24)), *UNSEEN_STATUSES]
        if statuses:
            sql += f" AND status IN ({','.join('?' * len(statuses))})"
            params += list(statuses)
        rows = await self.app.store.fetchall(sql + " ORDER BY created_at DESC LIMIT ?", [*params, limit])
        return [r["description"] for r in rows]

    async def formulate_queries(self, source: str, event_type: str, item: dict) -> dict[str, str]:
        kind = source_kind(source)
        self._model_calls += 1
        try:
            raw = await self.app.llm.complete_json(
                "fast",
                [
                    {"role": "system", "content": prompts.QUERY_FORMULATION_SYSTEM},
                    {
                        "role": "user",
                        "content": f"Trigger event: a {self._event_label(source, event_type, item)}.\n\nEvent data:\n"
                        + json.dumps(_trim_item(item, 2000), indent=2, default=str)
                        + "\n\nRespond with ONLY the JSON object mapping snake_case purposes to natural language search questions.",
                    },
                ],
            )
        except Exception as exc:
            log.warning("query formulation failed: %s", exc)
            raw = None
        queries: dict[str, str] = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                # small models sometimes echo the input ({"event_type": "gmail"}) instead of writing questions
                if isinstance(v, str) and len(v.split()) >= 2 and v.strip().lower() not in {source, event_type}:
                    queries[re.sub(r"[^a-z0-9_]+", "_", str(k).lower()).strip("_") or f"query_{len(queries)}"] = v.strip()
                if len(queries) >= 4:
                    break
        if not queries:
            queries = {"event_context": (extract_query_text(item, kind) or event_summary(item, kind))[:500]}
        return queries

    async def gather_context(
        self, source: str, event_type: str, item: dict, queries: dict[str, str], *, include_live: bool = True
    ) -> dict:
        results: dict[str, Any] = {}
        mem = self.app.memory
        for key, question in queries.items():
            entry: dict[str, Any] = {"query": question}
            if mem is not None:
                with contextlib.suppress(Exception):
                    entry["memories"] = [
                        f["content"] + act_until.note(f, resolve_tz(self.app.config.assistant.timezone))
                        for f in await mem.recall(question, top_k=5, for_action=True)  # not what is over (#651)
                    ]
                with contextlib.suppress(Exception):
                    hits = await mem.episodic.search(question, limit=3)
                    entry["past_conversations"] = [
                        h["content"][:600] for h in hits if h.get("similarity", 1.0) >= 0.3
                    ]
            results[key] = entry
        related = await self.related_tasks(f"{extract_query_text(item, source_kind(source))} {' '.join(queries.values())}")
        if related:
            results["related_tasks"] = related
        if include_live:
            live = await self.live_search(source, event_type, item, queries)
            if live:
                results["connected_apps_search"] = live
        return {"universal_search_results": results}

    async def _task_list(self) -> list[dict]:
        tasks = self.app.tasks
        for getter in ("list", "list_tasks"):
            if hasattr(tasks, getter):
                with contextlib.suppress(Exception):
                    items = await _maybe_await(getattr(tasks, getter)())
                    return [t for t in items or [] if isinstance(t, dict)]
        return []

    async def related_tasks(self, text: str, limit: int = 5) -> list[dict]:
        words = {w for w in re.findall(r"[a-z0-9]{4,}", text.lower())}
        scored = []
        for t in await self._task_list():
            if t.get("status") in INACTIVE_TASK_STATUSES:
                continue
            blob = f"{t.get('name', '')} {t.get('description', '')}".lower()
            overlap = sum(1 for w in words if w in blob)
            if overlap:
                scored.append((overlap, t))
        scored.sort(key=lambda x: -x[0])
        return [
            {
                "name": t.get("name"), "status": t.get("status"),
                "description": (t.get("description") or "")[:200],
                "next_execution_at": t.get("next_execution_at"),
            }
            for _, t in scored[:limit]
        ]

    async def _read_tool_names(self) -> list[str]:
        """Read-only tools of connected apps. ``registry.tools()`` already hides disconnected integrations and
        "never" tools; tools with an "ask" or "only if I asked" rule are left out because nobody is there to ask
        and nobody asked for this work (#140)."""
        if self.app.agent is None:
            return []
        return [
            t.name for t in self.app.registry.tools()
            if t.risk == Risk.read and t.plugin not in CONTEXT_EXCLUDED_PLUGINS and self.app.approvals.rule(t) not in {"ask", "if_asked"}
        ]

    async def live_search(self, source: str, event_type: str, item: dict, queries: dict[str, str]) -> str | None:
        rounds = self.cfg.context_agent_rounds
        if rounds <= 0 or self.app.agent is None:
            return None
        names = await self._read_tool_names()
        if not names:
            return None
        questions = "\n".join(f"- {q}" for q in queries.values())
        messages = [
            {"role": "system", "content": prompts.UNIFIED_SEARCH_SYSTEM},
            {
                "role": "user",
                "content": f"Trigger event ({self._event_label(source, event_type, item)}): "
                f"{event_summary(item, source_kind(source))}\n\nQuestions:\n{questions}",
            },
        ]
        result = LoopResult()
        ctx = self.app.agent.tool_context(None, "proactive", origin="proactive")  # look-ups only (ADR 0017)
        self._model_calls += 1
        try:
            async for _event in self.app.agent.run_loop(
                messages, ctx, result=result, role="fast", tool_names=names, max_rounds=rounds,
                use_approvals=False, source="proactive",
            ):
                pass
        except Exception as exc:
            log.warning("proactive live search failed: %s", exc)
            return None
        text = re.sub(r"</?(answer|think)>", "", result.text or "").strip()
        if result.tool_calls and (not text or text.startswith("I reached the step limit")):
            tool_outputs = [m["content"][:800] for m in result.messages if m.get("role") == "tool"][-5:]
            text = "\n".join(tool_outputs)
        if result.held:  # actions it wanted to take: the reasoner can offer them as a suggestion instead
            held = "; ".join(f"{h['tool']} {json.dumps(h['arguments'], default=str)[:200]}" for h in result.held[:3])
            note = f"Not done, because it needs the user's approval: {held}"[:LIVE_SEARCH_MAX_CHARS // 2]
            room = LIVE_SEARCH_MAX_CHARS - len(note) - 2  # cut the search text, never the held actions
            return f"{text[:room]}\n\n{note}".strip()
        return text[:LIVE_SEARCH_MAX_CHARS] or None

    async def run_reasoner(self, scratchpad: dict) -> dict:
        body = json.dumps(scratchpad, indent=1, default=str, ensure_ascii=False)
        if len(body) > 24_000:
            body = body[:24_000]
        messages = [
            {"role": "system", "content": prompts.PROACTIVE_REASONER_SYSTEM},
            {"role": "user", "content": prompts.REASONER_USER.format(scratchpad=body)},
        ]
        for attempt in (1, 2):
            self._model_calls += 1
            try:
                raw = await self.app.llm.complete_json(self.cfg.reasoner_role, messages)
            except Exception as exc:
                log.warning("proactive reasoner failed: %s", exc)
                return {"actionable": False, "error": str(exc)}
            if isinstance(raw, dict) and "actionable" in raw:
                return raw
            # small models sometimes echo the scratchpad back instead of deciding
            log.warning("proactive reasoner returned no decision (attempt %d)", attempt)
            messages = [
                *messages,
                {"role": "assistant", "content": json.dumps(raw, default=str)[:400]},
                {"role": "user", "content": prompts.REASONER_RETRY},
            ]
        return {"actionable": False, "error": "reasoner returned no decision"}

    async def known_types(self) -> list[dict]:
        rows = await self.app.store.fetchall("SELECT type_name, description FROM proactive_suggestion_types ORDER BY builtin DESC, type_name")
        return [dict(r) for r in rows]

    async def standardize_type(self, description: str) -> str:
        types = [t for t in await self.known_types() if t["type_name"] not in CODE_TYPES]
        names = [t["type_name"] for t in types]
        try:
            text = await self.app.llm.complete_text(
                "fast",
                [
                    {"role": "system", "content": prompts.SUGGESTION_TYPE_STANDARDIZER_SYSTEM},
                    {
                        "role": "user",
                        "content": f'Action Description:\n"{description}"\n\nAvailable Canonical Types:\n{json.dumps(types, indent=2)}',
                    },
                ],
            )
        except Exception as exc:
            log.warning("suggestion type standardization failed: %s", exc)
            return DEFAULT_TYPE
        cleaned = (text or "").strip().strip("`'\"").lower()
        found = next((n for n in names if re.search(rf"\b{re.escape(n)}\b", cleaned)), None)
        if found:
            return found
        m = re.search(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", cleaned)
        stype = m.group(0) if m else re.sub(r"[^a-z0-9]+", "_", " ".join(cleaned.split()[:5])).strip("_")
        stype = stype[:64] or DEFAULT_TYPE
        if stype in CODE_TYPES:
            return DEFAULT_TYPE
        await self.app.store.execute(
            "INSERT OR IGNORE INTO proactive_suggestion_types(type_name, description, builtin, created_at) VALUES(?,?,0,?)",
            (stype, description[:300], _iso(datetime.now(UTC))),
        )
        return stype

    def threshold_for(self, score: int) -> float:
        return round(max(0.40, min(0.95, self.cfg.base_confidence_threshold - 0.05 * score)), 4)

    async def handle_reasoner_result(
        self, result: dict, *, source: str, event_type: str, item: dict, context: dict | None = None,
        now: datetime | None = None, stype: str | None = None, came_back: bool = False,
        replacing: set[str] | None = None, quietly: bool = False,
    ) -> dict | None:
        now = now or datetime.now(UTC)
        if not isinstance(result, dict) or not result.get("actionable"):
            return None
        description = " ".join(str(result.get("suggestion_description") or "").split())
        if not description:
            return None
        repeats = await self._repeats_open(description, source, item, now, exclude_ids=replacing)
        # one kept for the brief hasn't been seen yet, and a newer message may not be able to wait: it takes over
        same = timing.fingerprint(item, source_kind(source))
        if any(r["status"] != "held" or r["fingerprint"] == same or source == "heartbeat" for r in repeats):
            log.info("suggestion %r duplicates one still open", description)
            return None
        try:
            confidence = max(0.0, min(1.0, float(result.get("confidence_score") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        stype = stype or await self.standardize_type(str(result.get("suggestion_type_description") or description))
        score = (await self.preference_scores()).get(stype, 0)
        threshold = self.threshold_for(score)
        if came_back:  # the dismissal that raised the threshold was about another version
            threshold = min(threshold, confidence)
        details = result.get("suggestion_action_details")
        kind = source_kind(source)
        source_event = {
            "source": source, "event_type": event_type, "summary": event_summary(item, kind),
            "item_id": str(item.get("id")) if item.get("id") else None,
        }
        if item.get("_member_ids"):
            source_event["member_ids"] = [str(mid) for mid in item["_member_ids"]]
        if item.get("url"):
            source_event["url"] = item["url"]
        if source == "webhook" and item.get("name"):
            source_event["hook_name"] = str(item["name"])
        payload = {
            "suggestion": {
                "suggestion_type": stype,
                "description": description,
                "action_details": details if isinstance(details, dict) else {"action_type": stype},
                "reasoning": str(result.get("reasoning") or ""),
                "confidence": round(confidence, 3),
                "source_event": source_event,
            },
            "status": "pending",
            "task_id": None,
        }
        pruned = {
            "universal_search_results": (context or {}).get("universal_search_results"),
            "trigger_event": {"event_type": source, "event": event_type, "summary": source_event["summary"], "url": item.get("url")},
        }
        return await self._deliver(payload, pruned, threshold=threshold, now=now, item=item, takes_over=repeats, quietly=quietly)

    def _quiet(self, now: datetime) -> bool:
        spec = self.cfg.quiet_hours
        return bool(spec) and in_quiet_hours(spec, now.astimezone(resolve_tz(self.app.config.assistant.timezone)))

    @staticmethod
    def _row_member_ids(row: Any) -> tuple[set[str], bool]:
        ids: set[str] = set()
        is_group = False
        if row["item_id"]:
            ids.add(str(row["item_id"]))
        try:
            raw = row["payload"]
        except (KeyError, IndexError):
            raw = None
        if raw:
            with contextlib.suppress(Exception):
                ev = (json.loads(raw).get("suggestion") or {}).get("source_event") or {}
                mids = [str(mid) for mid in (ev.get("member_ids") or ()) if mid]
                if mids:
                    is_group = True
                    ids.update(mids)
        return ids, is_group

    async def _repeats_open(
        self, description: str, source: str, item: dict, now: datetime, *, exclude_ids: set[str] | None = None
    ) -> list[Any]:
        """The same suggestion where it is still open. One about this very event before it changed doesn't count: the
        new one replaces it; disjoint groups of calendar events never shadow each other."""
        rows = await self.app.store.fetchall(
            "SELECT id, notification_id, status, description, source, item_id, fingerprint, payload FROM proactive_suggestions WHERE status = 'held'"
            " OR (status IN ('pending', 'deferred') AND created_at >= ?) ORDER BY created_at DESC LIMIT 50",
            (_iso(now - timedelta(hours=24)),),
        )
        own = (source, str(item.get("id"))) if item.get("changed_from") or timing.is_cancelled(item) else None
        skip = exclude_ids or set()
        cand_group_ids = {str(mid) for mid in (item.get("_member_ids") or ()) if mid}
        cand_ids = cand_group_ids or ({str(item["id"])} if source == "gcalendar" and item.get("id") else set())
        out = []
        for r in rows:
            if r["id"] in skip or (r["source"], r["item_id"]) == own:
                continue
            if source == "gcalendar" and r["source"] == "gcalendar" and cand_ids:
                row_ids, row_is_group = self._row_member_ids(r)
                if (cand_group_ids or row_is_group) and row_ids and cand_ids.isdisjoint(row_ids):
                    continue
            if similar(description, r["description"]):
                out.append(r)
        return out

    async def _superseded(self, source: str, item: dict, changed: bool) -> set[str]:
        """Suggestions the reasoner isn't told about, because a new one would take their place: kept ones the user hasn't
        seen about the same conversation or event, and any open one about an event that changed."""
        topic = timing.topic(item, source_kind(source))
        rows = await self.app.store.fetchall(
            "SELECT description, status, item_id, topic, thread_id FROM proactive_suggestions"
            " WHERE source = ? AND status IN ('held', 'pending', 'deferred')", (source,),
        )
        return {r["description"] for r in rows if (changed and r["item_id"] == str(item.get("id")))
                or (r["status"] == "held" and self._same_topic(r, topic, item.get("thread_id")))}

    def _change_times(self, item: dict) -> tuple[datetime | None, datetime | None]:
        """When a changed event started before and starts now."""
        tz = resolve_tz(self.app.config.assistant.timezone)
        after = timing.parse_time(item.get("start"), tz)
        if timing.is_cancelled(item):
            return after, after  # it was due then, whatever came before
        return timing.parse_time((item.get("changed_from") or {}).get("start"), tz), after

    def _touches_today(self, item: dict, now: datetime) -> bool:
        tz = resolve_tz(self.app.config.assistant.timezone)
        return now.astimezone(tz).date() in {d.astimezone(tz).date() for d in self._change_times(item) if d}

    def _change_today(self, item: dict, now: datetime) -> dict | None:
        """The suggestion for a calendar event that changed and is, or was, today or in the next hours; None for any
        other change."""
        tz = resolve_tz(self.app.config.assistant.timezone)
        old = item.get("changed_from") or {}
        cancelled = timing.is_cancelled(item)
        before, after = self._change_times(item)
        end_dt = timing.parse_time(item.get("end"), tz)
        if after is None or (after < now and (end_dt is None or end_dt <= now)):
            return None
        if not self._touches_today(item, now) and not any(now <= d <= now + SOON for d in (before, after) if d):
            return None
        name = " ".join(str(item.get("summary") or "An event").split())[:80]
        today, later = now.astimezone(tz).date(), self._quiet(now)

        def at(value: datetime) -> str:  # "tomorrow" is wrong once it is read tomorrow
            return timing.when(value, now, tz, lasting=later or value.astimezone(tz).date() != today)

        new = at(after)
        if cancelled:
            what = f"{quoted(name, 80)} {new} was cancelled"
        elif before is None or before == after:
            what = f"{quoted(name, 80)} {new} changed"
            if item.get("location") and item.get("location") != old.get("location"):
                what = f'{quoted(name, 80)} {new} is now in {quoted(item["location"], 60)}'
        else:
            what = f"{quoted(name, 80)} moved from {at(before)} to {new}"
        return {
            "actionable": True, "confidence_score": 1.0,
            "suggestion_description": f"{what}. " + ("Check what else depended on it?" if cancelled else "Check your day for clashes?"),
            "reasoning": "Something on your calendar for today or the next hours changed.",
            "suggestion_action_details": {
                "action_type": "check_what_depended_on_it" if cancelled else "check_calendar_clashes", "event": name, "start": item.get("start"), "end": item.get("end"),
                "instructions": (
                    "The event was cancelled. Look for other events, tasks and reminders tied to it and say what may need "
                    "changing. Do not change anything." if cancelled else
                    "Look at the calendar around the new time, say what clashes and what to prepare. Do not move or change "
                    "anything."
                ),
            },
        }

    async def next_brief_at(self, now: datetime) -> datetime | None:
        """When the next Daily or Evening Brief runs; None when none is set up, they are paused, or the next one is too
        far away to keep anything for it. One that is overdue (the computer slept) or running counts as now: the
        scheduler starts it, or moves it to its next time, on its next look."""
        times = []
        for kind in ("morning", "evening"):
            task = await self.brief.task(kind) or {}
            at, status = timing.parse_time(task.get("next_execution_at")), task.get("status")
            if status == "processing":
                started = timing.parse_time(task.get("last_execution_at"))
                at = now if started is not None and now - started < BRIEF_RUN_MAX else None
            elif status not in ("active", "pending"):
                at = None
            if task.get("enabled") and at is not None and at < now + timedelta(days=HELD_MAX_DAYS):
                times.append(max(at, now))
        return min(times, default=None)

    async def _dismissed_versions(self, source: str, item: dict, now: datetime) -> list[Any]:
        """Dismissed suggestions about earlier versions of this item, newest first, when it has really changed since.
        Code decides that, not the model. Empty when nothing changed, and when the user keeps dismissing it."""
        kind = source_kind(source)
        fingerprint = timing.fingerprint(item, kind)
        rows = [r for r in await self._settled(now) if r["status"] == "dismissed" and r["source"] == source
                and self._same_topic(r, timing.topic(item, kind), item.get("thread_id"))]
        if len(rows) >= DISMISSED_ENOUGH or (not self._just_changed(item, kind) and any(r["fingerprint"] == fingerprint for r in rows)):
            return []
        return rows

    @staticmethod
    def _just_changed(item: dict, kind: str) -> bool:
        """A calendar event code saw change right now. It may be back to a version the user dismissed: that is news too."""
        return kind == "gcalendar" and (bool(item.get("changed_from")) or timing.is_cancelled(item))

    @staticmethod
    def _same_topic(row: Any, topic: str | None, thread_id: Any) -> bool:
        return bool((topic and row["topic"] == topic) or (thread_id and row["thread_id"] == str(thread_id)))

    async def _settled(self, now: datetime) -> list[Any]:
        """Suggestions the user dismissed or let run out lately, newest first."""
        return await self.app.store.fetchall(
            "SELECT suggestion_type, description, status, source, fingerprint, topic, thread_id, actioned_at FROM proactive_suggestions"
            " WHERE (status = 'dismissed' OR (status = 'expired' AND delivered_at IS NOT NULL)) AND actioned_at >= ?"
            " ORDER BY actioned_at DESC LIMIT 200",
            (_iso(now - timedelta(days=max(REPEAT_DAYS, self.cfg.dismissed_quiet_days))),),
        )

    async def _facts(self, s: dict, item: dict, fingerprint: str, now: datetime) -> timing.Facts:
        """What code knows about a suggestion's urgency (``timing.decide``)."""
        source = s["source_event"]["source"]
        kind, tz = source_kind(source), resolve_tz(self.app.config.assistant.timezone)
        rows = await self._settled(now)
        quiet_since = _iso(now - timedelta(days=self.cfg.dismissed_quiet_days))
        dismissed = next((r["actioned_at"] for r in rows if r["status"] == "dismissed" and r["source"] == source
                          and r["fingerprint"] == fingerprint and r["actioned_at"] >= quiet_since), None)
        repeat_since = _iso(now - timedelta(days=REPEAT_DAYS))
        follow_up = s.get("follow_up") if isinstance(s.get("follow_up"), dict) else {}
        topic, thread_id = timing.topic(item, kind), item.get("thread_id") or follow_up.get("thread_id")
        waiting_on_you = follow_up.get("kind") == followups.WAITING_ON_YOU
        changed = s["suggestion_type"] == CHANGE_TYPE
        if self._just_changed(item, kind):
            dismissed = None
        same = [r for r in rows if r["source"] == source and self._same_topic(r, topic, thread_id)]
        # an earlier version of the same thing isn't a repeat: it really changed since. Until it was dismissed often.
        if sum(1 for r in same if r["status"] == "dismissed") < DISMISSED_ENOUGH:
            repeats = [r for r in rows if r not in same and similar(s["description"], r["description"])]
        else:
            repeats = [r for r in rows if r in same or similar(s["description"], r["description"])]
        due_at = timing.due_time(item, kind, tz)
        if kind == "gcalendar" and changed and due_at is not None and due_at <= now:
            end_dt = timing.parse_time(item.get("end"), tz)
            if end_dt is not None and end_dt > now:
                due_at = end_dt
        return timing.Facts(
            now=now, next_brief=await self.next_brief_at(now), source=source, tz=tz,
            due_at=due_at, starts=kind == "gcalendar",
            changed_today=changed and self._touches_today(item, now), changed_soon=changed,
            person_waiting=str(follow_up.get("person") or "Someone") if waiting_on_you else "",
            waiting_on_them=bool(follow_up) and not waiting_on_you,
            bulk=kind == "gmail" and not follow_up and timing.reads_like_bulk(item),
            repeats=sum(1 for r in repeats if r["actioned_at"] >= repeat_since),
            type_score=(await self.preference_scores()).get(s["suggestion_type"], 0),
            dismissed_at=timing.parse_time(dismissed),
        )

    async def _deliver(
        self, payload: dict, context: dict, *, threshold: float, now: datetime, item: dict | None = None,
        takes_over: list[Any] | None = None, quietly: bool = False,
    ) -> dict | None:
        """Decide when the suggestion is told and store that before anything is sent. None when it stays quiet.
        ``takes_over``: kept ones that say the same and that this one replaces. ``quietly``: listed without an alert."""
        s = payload["suggestion"]
        source, item = s["source_event"]["source"], item or {}
        # every check-in looks the same from outside: what it suggests is what makes it the same one
        about = {"summary": s["description"]} if source == "heartbeat" or not item else item
        fingerprint = timing.fingerprint(about, source_kind(source))
        facts = await self._facts(s, item, fingerprint, now)
        if s["confidence"] < threshold:
            decision = timing.Decision(timing.QUIET, "Sentient wasn't sure enough that it would help "
                                                     f"({s['confidence']:.0%} sure, it needs {threshold:.0%})")
        else:
            decision = timing.decide(facts)
        unclear = decision.outcome == timing.ASK
        if unclear:
            decision = timing.answered(None)  # kept for the brief until the model says otherwise
        status = {timing.NOW: "deferred", timing.BRIEF: "held", timing.QUIET: "dropped"}[decision.outcome]
        payload["timing"] = {"decision": decision.outcome, "reason": decision.reason}
        sid = new_id()
        await self.app.store.execute(
            "INSERT INTO proactive_suggestions(id, notification_id, suggestion_type, description, status, confidence,"
            " threshold, source, event_type, item_id, payload, context, created_at, decision, reason, fingerprint, due_at,"
            " topic, thread_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                sid, new_id(), s["suggestion_type"], s["description"], status, s["confidence"], threshold,
                source, s["source_event"]["event_type"], s["source_event"].get("item_id"),
                json.dumps(payload, default=str), json.dumps(context, default=str)[:20_000], _iso(now),
                decision.outcome, decision.reason, fingerprint, _iso(facts.due_at) if facts.due_at else None,
                timing.topic(item, source_kind(source)), item.get("thread_id") or (s.get("follow_up") or {}).get("thread_id"),
            ),
        )
        log.info("suggestion %s (%s): %s, %s", sid, s["suggestion_type"], decision.outcome, decision.reason)
        if status == "dropped":
            return None
        if item.get("changed_from") or timing.is_cancelled(item):
            await self._replace_older(sid, source, s["source_event"].get("item_id"), now)
        await self._replace(takes_over or [], now)
        record = {"id": sid, "notification_id": None, "status": status, "threshold": threshold, "suggestion": s}
        if unclear and not quietly:
            answer = await self._ask_timing(s, item, facts)
            if answer is None or not await self._decide_again(sid, payload, timing.answered(answer), now):
                return record
            status = record["status"] = "deferred" if answer == timing.NOW else "held"
        if status == "held":
            return record
        if self._quiet(now) and not quietly:
            log.info("quiet hours: suggestion %s deferred", sid)
            return record
        return await self._notify(sid, payload, record, silent=quietly)

    async def _ask_timing(self, s: dict, item: dict, facts: timing.Facts) -> str | None:
        """One short question for the fast model; None when it gives no usable answer."""
        body = item.get("body") or item.get("snippet") or item.get("description") or ""
        text = body if isinstance(body, str) else json.dumps(body, default=str, ensure_ascii=False)
        about = str(s["source_event"].get("summary") or "")
        try:
            reply = await self.app.llm.complete_text("fast", timing.ask_messages(s["description"], about, text, facts))
        except Exception as exc:
            log.warning("asking when to tell a suggestion failed: %s", exc)
            return None
        return timing.parse_answer(reply)

    async def _decide_again(self, sid: str, payload: dict, decision: timing.Decision, now: datetime) -> bool:
        """Change a held suggestion's decision. False when a brief took it, or it was settled, in the meantime."""
        payload["timing"] = {"decision": decision.outcome, "reason": decision.reason}
        cur = await self.app.store.execute(
            "UPDATE proactive_suggestions SET status = ?, decision = ?, reason = ?, payload = ?, delivered_at = ?"
            " WHERE id = ? AND status = 'held' AND brief_id IS NULL",
            ("deferred" if decision.outcome == timing.NOW else "held", decision.outcome, decision.reason,
             json.dumps(payload, default=str), _iso(now) if decision.outcome == timing.NOW else None, sid),
        )
        return cur.rowcount > 0

    async def _replace_older(self, sid: str | None, source: str, item_id: str | None, now: datetime) -> None:
        """The event changed: suggestions about how it was before are out of date (``sid`` is the new one)."""
        if not item_id:
            return
        rows = await self.app.store.fetchall(
            "SELECT id, notification_id, item_id, payload FROM proactive_suggestions WHERE source = ? AND id != ?"
            " AND status IN ('pending', 'deferred', 'held')", (source, sid or ""),
        )
        matching = [r for r in rows if r["item_id"] == item_id or (source == "gcalendar" and item_id in self._row_member_ids(r)[0])]
        await self._replace(matching, now)

    async def _replace(self, rows: list[Any], now: datetime) -> None:
        for r in rows:
            await self.app.store.execute(
                "UPDATE proactive_suggestions SET status = 'replaced', actioned_at = ? WHERE id = ?", (_iso(now), r["id"])
            )
            await self._expire_note(r["notification_id"])

    async def _expire_note(self, notification_id: str | None) -> None:
        if not notification_id:
            return
        with contextlib.suppress(Exception):
            note = await self.app.notifications.get(notification_id)
            if note is not None and note["payload"].get("status", "pending") == "pending":
                await self.app.notifications.update_payload(notification_id, {**note["payload"], "status": "expired"})
                await self.app.notifications.mark_read(notification_id)

    @staticmethod
    def notification_title(suggestion: dict) -> str:
        """'Gmail: Jane Doe: Meeting about Project Phoenix' says what the suggestion is about at a glance."""
        ev = suggestion.get("source_event") or {}
        source = str(ev.get("source") or "")
        label = SOURCE_LABELS.get(source, "Sentient")
        about = " ".join(str(ev.get("hook_name") or ev.get("summary") or "").split())
        if source == "heartbeat" or not about:
            return f"Suggestion from {label}"
        title = f"{label}: {about}"
        return title if len(title) <= 90 else title[:89].rstrip() + "…"

    async def _notify(
        self, sid: str, payload: dict, record: dict, *, silent: bool = False, settle: bool = True
    ) -> dict:
        """Post the suggestion under the notification id its row reserved. After a power cut in the middle the note
        is there or it is not, so it is never posted twice and never lost. ``silent``: listed without an alert.
        ``settle=False`` leaves the row as it is, for a brief that isn't posted yet."""
        store, s = self.app.store, payload["suggestion"]
        await store.execute(
            "UPDATE proactive_suggestions SET notification_id = ? WHERE id = ? AND notification_id IS NULL", (new_id(), sid)
        )
        row = await store.fetchone("SELECT notification_id FROM proactive_suggestions WHERE id = ?", (sid,))
        if row is None:  # its app was disconnected and forgotten in the meantime
            return record
        nid = row["notification_id"]
        note = await self.app.notifications.get(nid)
        if note is not None and not silent and (note["payload"].get("timing") or {}).get("decision") == timing.BRIEF:
            # a brief cut off by a power cut had listed it without an alert, and now it can't wait: tell it properly
            await self.app.notifications.delete(nid)
            note = None
        if note is None:
            message = followups.notification_message(s) if s.get("follow_up") else s["description"]
            with contextlib.suppress(sqlite3.IntegrityError):  # the periodic check posted it a moment ago
                await self.app.notifications.create(
                    "proactive", message, title=self.notification_title(s), payload=payload, notification_id=nid,
                    silent=silent,
                )
        if not settle:
            return record
        await store.execute(
            "UPDATE proactive_suggestions SET status = 'pending', delivered_at = ? WHERE id = ? AND status IN ('deferred', 'held')",
            (_iso(datetime.now(UTC)), sid),
        )
        return {**record, "notification_id": nid, "status": "pending"}

    async def flush_deferred(self, now: datetime | None = None) -> int:
        now = now or datetime.now(UTC)
        if self._quiet(now):
            return 0
        rows = await self.app.store.fetchall(
            "SELECT id, source, payload, threshold, created_at, delivered_at, due_at FROM proactive_suggestions WHERE status = 'deferred'"
            " ORDER BY created_at"
        )
        sent = 0
        for r in rows:
            over = r["source"] == "gcalendar" and r["due_at"] and r["due_at"] <= _iso(now)  # it started meanwhile
            if over or (r["delivered_at"] or r["created_at"]) < _iso(now - timedelta(hours=24)):
                await self.app.store.execute("UPDATE proactive_suggestions SET status = 'expired' WHERE id = ?", (r["id"],))
                continue
            payload = json.loads(r["payload"])
            await self._notify(r["id"], payload, {"id": r["id"], "threshold": r["threshold"], "suggestion": payload["suggestion"]})
            sent += 1
        return sent

    # ------------------------------------------------------------------ suggestions kept for the brief (#574)
    async def held(self, limit: int, *, also: set[str] | None = None) -> list[dict]:
        """Suggestions waiting for the next brief, what is due soonest first, then oldest first. ``also``: ones an
        earlier copy of the same brief showed, while they are still unanswered."""
        if not self.cfg.enabled:
            return []
        ids = sorted(also or ())
        rows = await self.app.store.fetchall(
            "SELECT id, notification_id, item_id, payload, reason FROM proactive_suggestions WHERE status = 'held'"
            f" OR (status = 'pending' AND id IN ({','.join('?' * len(ids))}))"
            " ORDER BY status = 'pending' DESC, due_at IS NULL, due_at, created_at LIMIT ?", [*ids, limit],
        )
        return [{**dict(r), "suggestion": json.loads(r["payload"])["suggestion"]} for r in rows]

    async def claim_held(self, ids: list[str], brief_id: str) -> None:
        """Before a brief is posted: note which brief shows these, then list each one so its buttons work."""
        for sid in ids:
            await self.app.store.execute(
                "UPDATE proactive_suggestions SET brief_id = ? WHERE id = ? AND status = 'held'", (brief_id, sid)
            )
        for sid in ids:
            await self._list_held(sid, settle=False)

    async def settle_held(self, brief_id: str) -> None:
        """The brief is posted: what it shows now waits for the user's answer."""
        for r in await self.app.store.fetchall(
            "SELECT id FROM proactive_suggestions WHERE status = 'held' AND brief_id = ?", (brief_id,)
        ):
            await self._list_held(r["id"])

    async def _list_held(self, sid: str, *, settle: bool = True) -> None:
        row = await self.app.store.fetchone(
            "SELECT payload, status FROM proactive_suggestions WHERE id = ?", (sid,)
        )
        if row is None or row["status"] != "held":
            return
        await self._notify(sid, json.loads(row["payload"]), {"id": sid}, silent=True, settle=settle)

    async def check_held(self, now: datetime | None = None) -> None:
        """Every minute: finish or take back what a brief was showing when the power went, tell now what can no longer
        wait for the next brief, and list the rest quietly when no brief is coming any more."""
        now = now or datetime.now(UTC)
        if self.held_lock.locked():  # a brief is being made and may wait for the model: look again in a minute
            return
        async with self.held_lock:
            store = self.app.store
            for r in await store.fetchall(
                "SELECT DISTINCT brief_id FROM proactive_suggestions WHERE status = 'held' AND brief_id IS NOT NULL"
            ):
                if await self.app.notifications.get(r["brief_id"]) is not None:
                    await self.settle_held(r["brief_id"])
                else:  # that brief was never posted
                    await store.execute(
                        "UPDATE proactive_suggestions SET brief_id = NULL WHERE status = 'held' AND brief_id = ?", (r["brief_id"],)
                    )
            rows = await store.fetchall("SELECT id, payload, due_at FROM proactive_suggestions WHERE status = 'held'")
            if not rows:
                return
            next_brief, tz = await self.next_brief_at(now), resolve_tz(self.app.config.assistant.timezone)
            for r in rows:
                if next_brief is None:
                    await self._list_held(r["id"])
                    continue
                due, payload = timing.parse_time(r["due_at"]), json.loads(r["payload"])
                if due is not None and due <= now:  # an errand counts as due the day before, and its day may be today
                    due = timing.parse_time(errands.still_due(payload["suggestion"]["action_details"], now, tz))
                if due is None or not now < due <= next_brief:
                    continue
                starts = payload["suggestion"]["source_event"].get("source") == "gcalendar"
                again = timing.decide(timing.Facts(now=now, next_brief=next_brief, due_at=due, starts=starts, tz=tz))
                await self._decide_again(r["id"], payload, again, now)  # sent by flush_deferred, after quiet hours

    async def expire_stale(self, now: datetime | None = None) -> int:
        """Expire pending suggestions nobody acted on: after ``suggestion_ttl_hours`` (check-ins after
        12 h at most), and calendar suggestions once their event has started."""
        now = now or datetime.now(UTC)
        store = self.app.store
        rows = await store.fetchall(
            "SELECT s.id, s.notification_id, s.source, s.status, s.created_at, s.delivered_at,"
            " COALESCE(s.due_at, seen.starts_at) AS starts_at"  # due_at: an all-day event counts until the day is over
            " FROM proactive_suggestions s"
            " LEFT JOIN proactive_seen seen ON seen.source = s.source AND seen.item_id = s.item_id"
            " WHERE s.status = 'pending' OR (s.status = 'held' AND s.brief_id IS NULL)"
        )
        ttl = self.cfg.suggestion_ttl_hours
        expired = 0
        for r in rows:
            hours = min(ttl, HEARTBEAT_TTL_HOURS) if r["source"] == "heartbeat" else ttl
            if r["status"] == "held":  # nobody has seen it yet: it waits for its brief, within reason
                hours = HELD_MAX_DAYS * 24
            stale = (r["delivered_at"] or r["created_at"]) < _iso(now - timedelta(hours=hours))
            started = r["source"] == "gcalendar" and r["starts_at"] and r["starts_at"] <= _iso(now)
            if not (stale or started):
                continue
            await store.execute(
                "UPDATE proactive_suggestions SET status = 'expired', actioned_at = ? WHERE id = ?", (_iso(now), r["id"])
            )
            await self._expire_note(r["notification_id"])
            expired += 1
        return expired

    # ------------------------------------------------------------------ follow-ups (dropped email threads)
    async def _followups_due(self, now: datetime) -> bool:
        """Once a day, from FOLLOWUP_LOCAL_TIME in the user's timezone."""
        tz = resolve_tz(self.app.config.assistant.timezone)
        local = now.astimezone(tz)
        if local.time() < FOLLOWUP_LOCAL_TIME:
            return False
        raw = await self.app.store.get_meta(FOLLOWUP_META)
        last = followups.parse_when(raw)
        return last is None or last.astimezone(tz).date() < local.date()

    async def _followup_known(self, source: str, key: str) -> bool:
        """Already suggested (pending, approved, dismissed or expired) or already judged by the model."""
        if await self._already_suggested(source, key):
            return True
        row = await self.app.store.fetchone(
            "SELECT 1 AS x FROM proactive_seen WHERE source = ? AND item_id = ?", (FOLLOWUP_SEEN_SOURCE, f"{source}:{key}")
        )
        return row is not None

    async def _mark_followup_checked(self, c: followups.Candidate, now: datetime) -> None:
        await self.app.store.execute(
            "INSERT OR IGNORE INTO proactive_seen(source, item_id, event_type, item, starts_at, seen_at) VALUES(?,?,?,?,?,?)",
            (FOLLOWUP_SEEN_SOURCE, f"{c.source}:{c.key}", followups.EVENT_TYPE, None, None, _iso(now)),
        )

    async def followup_candidates(self, now: datetime | None = None) -> list[followups.Candidate]:
        """Threads from the email accounts in ``followups.sources`` that are connected, pass the deterministic
        filters and are new."""
        now = now or datetime.now(UTC)
        fu = self.cfg.followups
        fetch = getattr(self.app.integrations, "recent_threads", None)
        if not callable(fetch):
            return []
        out: list[followups.Candidate] = []
        wanted = {str(s).strip().lower() for s in fu.sources}
        for source in FOLLOWUP_SOURCES:
            if source not in wanted or not await self._is_connected(source):
                continue
            try:
                data = await _maybe_await(fetch(
                    source, newer_than_days=fu.max_age_days,
                    idle_days=min(fu.waiting_on_you_days, fu.waiting_on_them_days), limit=FOLLOWUP_SCAN_THREADS,
                ))
            except Exception as exc:  # one account failing never stops the other
                log.warning("follow-ups: reading %s failed: %s", source, exc)
                continue
            me = {str(a).lower() for a in (data or {}).get("addresses") or []}
            if redact.enabled(self.app):
                for thread in (data or {}).get("threads") or []:
                    thread["messages"] = [redact.hide_email_secrets(dict(m)) for m in thread.get("messages") or []]
            user = await self._user_email(source)
            if user:
                me.add(user.lower())
            for thread in (data or {}).get("threads") or []:
                c, why = followups.classify(source, thread, me, fu, now)
                if c is None:
                    log.debug("follow-ups: skipped %s thread %s: %s", source, thread.get("thread_id"), why)
                    continue
                if await self._followup_known(source, c.key):
                    continue
                out.append(c)
        out.sort(key=lambda c: (c.kind != followups.WAITING_ON_YOU, -followups.parse_when(c.last["date"]).timestamp()))  # type: ignore[union-attr]
        return out

    async def run_followups(self, *, now: datetime | None = None) -> list[dict]:
        """One follow-up check: deterministic filters, then the fast model per candidate (at most
        FOLLOWUP_MAX_CANDIDATES), at most ``followups.max_suggestions`` suggestions. Never sends anything."""
        now = now or datetime.now(UTC)
        fu = self.cfg.followups
        if not (self.cfg.enabled and fu.enabled) or self._followup_lock.locked():
            return []
        async with self._followup_lock:
            await self.app.store.set_meta(FOLLOWUP_META, now.isoformat())
            delivered: list[dict] = []
            for c in (await self.followup_candidates(now))[:FOLLOWUP_MAX_CANDIDATES]:
                if len(delivered) >= fu.max_suggestions:
                    break
                try:
                    record = await self._follow_up(c, now)
                except Exception:
                    log.exception("follow-up for %s thread %s failed", c.source, c.key)
                    continue
                if record is not None:
                    delivered.append(record)
            return delivered

    async def _follow_up(self, c: followups.Candidate, now: datetime) -> dict | None:
        messages = followups.build_messages(
            c, self.app.config.assistant.user_name, prompts.FOLLOW_UP_SYSTEM,
            prompts.FOLLOW_UP_WAITING_ON_YOU, prompts.FOLLOW_UP_WAITING_ON_THEM,
        )
        try:
            text = await self.app.llm.complete_text("fast", messages)
        except Exception as exc:
            log.warning("follow-up model call failed: %s", exc)
            return None
        decision = followups.parse_decision(text)
        if decision is None:
            log.info("follow-up for %s %s: no usable answer from the model, trying again next check", c.source, c.key)
            return None
        if decision.needed and followups.has_placeholder(decision.draft):
            # the draft would be sent exactly as written: drop it now, ask again next check
            log.info("follow-up for %s %s: the draft has a placeholder, trying again next check", c.source, c.key)
            return None
        if decision.needed and (copied := followups.copied_from_them(c, decision.draft)):
            # an address or a link from the other person's text in the user's own words (#144): drop it, ask again
            log.info("follow-up for %s %s: the draft copies %s from their message, trying again next check",
                     c.source, c.key, copied)
            return None
        await self._mark_followup_checked(c, now)
        if not decision.needed:
            log.info("follow-up for %s %s: the model says no follow-up is needed", c.source, c.key)
            return None
        stype = followups.TYPE_FOR[c.kind]
        threshold = self.threshold_for((await self.preference_scores()).get(stype, 0))
        if decision.confidence < threshold:
            log.info("follow-up %s suppressed: confidence %.2f < threshold %.2f", stype, decision.confidence, threshold)
        payload = {
            "suggestion": followups.suggestion_for(c, decision, confidence=decision.confidence),
            "status": "pending",
            "task_id": None,
        }
        context = {"follow_up": {"kind": c.kind, "thread_id": c.thread.get("thread_id"), "days_waiting": c.days,
                                 "last_message_at": c.last.get("date")}}
        return await self._deliver(payload, context, threshold=threshold, now=now, item=c.last)

    # ------------------------------------------------------------------ feedback & preferences
    async def preference_scores(self) -> dict[str, int]:
        rows = await self.app.store.fetchall("SELECT suggestion_type, score FROM proactive_preferences")
        return {r["suggestion_type"]: int(r["score"]) for r in rows}

    async def record_feedback(self, suggestion_type: str, positive: bool) -> None:
        """v2 learning: +1 on approve, -1 on dismiss."""
        await self.app.store.execute(
            "INSERT INTO proactive_preferences(suggestion_type, score, approvals, dismissals, updated_at) VALUES(?,?,?,?,?)"
            " ON CONFLICT(suggestion_type) DO UPDATE SET score = score + excluded.score,"
            " approvals = approvals + excluded.approvals, dismissals = dismissals + excluded.dismissals,"
            " updated_at = excluded.updated_at",
            (suggestion_type, 1 if positive else -1, int(positive), int(not positive), _iso(datetime.now(UTC))),
        )

    async def undo_feedback(self, suggestion_type: str, positive: bool) -> None:
        """Take back one earlier ``record_feedback`` (a Daily Brief rating the user changed)."""
        await self.app.store.execute(
            "UPDATE proactive_preferences SET score = score - ?, approvals = MAX(0, approvals - ?),"
            " dismissals = MAX(0, dismissals - ?), updated_at = ? WHERE suggestion_type = ?",
            (1 if positive else -1, int(positive), int(not positive), _iso(datetime.now(UTC)), suggestion_type),
        )

    async def preferences(self) -> list[dict]:
        rows = await self.app.store.fetchall(
            "SELECT suggestion_type, score, approvals, dismissals FROM proactive_preferences ORDER BY suggestion_type"
        )
        return [
            {
                "suggestion_type": r["suggestion_type"], "score": int(r["score"]),
                "threshold": self.threshold_for(int(r["score"])),
                "approvals": int(r["approvals"]), "dismissals": int(r["dismissals"]),
            }
            for r in rows
        ]

    async def reset_preference(self, suggestion_type: str) -> bool:
        cur = await self.app.store.execute(
            "DELETE FROM proactive_preferences WHERE suggestion_type = ?", (suggestion_type,)
        )
        return cur.rowcount > 0

    @staticmethod
    def task_prompt(suggestion: dict) -> str:
        """v2 create_task_from_suggestion: name from the description, body from details + reasoning + trigger."""
        ev =suggestion.get("source_event") or {}
        parts = [
            str(suggestion.get("description") or "Proactive task"),
            "Action details:\n" + json.dumps(suggestion.get("action_details") or {}, indent=2, default=str),
        ]
        if suggestion.get("reasoning"):
            parts.append(f"Why this was suggested: {suggestion['reasoning']}")
        if ev.get("summary"):
            parts.append(f"Triggered by {ev.get('source')} {ev.get('event_type')}: {ev['summary']}" + (f" ({ev['url']})" if ev.get("url") else ""))
        return "\n\n".join(parts)

    async def act_on_suggestion(self, notification_id: str, action: str) -> dict:
        action = action.strip().lower()
        action = {"approved": "approve", "dismissed": "dismiss"}.get(action, action)  # v2 spelling
        if action not in {"approve", "dismiss"}:
            raise SuggestionError(400, "action must be approve or dismiss")
        note = await self.app.notifications.get(notification_id)
        if note is None or note["kind"] != "proactive" or not isinstance(note["payload"].get("suggestion"), dict):
            raise SuggestionError(404, "suggestion not found")
        payload = note["payload"]
        if payload.get("status", "pending") != "pending":
            raise SuggestionError(409, f"suggestion already {payload.get('status')}")
        # claim it before the first await: two clicks at once (window and Telegram) must not send twice
        if notification_id in self._acting:
            raise SuggestionError(409, "suggestion already being handled")
        self._acting.add(notification_id)
        try:
            return await self._act_on_suggestion(notification_id, note, payload, action)
        finally:
            self._acting.discard(notification_id)

    async def _act_on_suggestion(self, notification_id: str, note: dict, payload: dict, action: str) -> dict:
        suggestion = payload["suggestion"]
        stype = suggestion.get("suggestion_type") or DEFAULT_TYPE
        task_id = None
        if action == "approve":
            tasks = self.app.tasks
            context = {
                "source": "proactive", "suggestion_type": stype, "notification_id": notification_id,
                "trigger_event": suggestion.get("source_event"),
            }
            if isinstance(suggestion.get("follow_up"), dict):
                # "Send reply" showed the exact draft: that click approves this one exact call, so the task runs
                # now with the arguments fixed (no plan to approve, no model in between)
                if not hasattr(tasks, "create_approved_call"):
                    raise SuggestionError(503, "tasks are not available yet")
                call = followups.send_call(suggestion)
                try:
                    created = await _maybe_await(tasks.create_approved_call(
                        call["name"], call["tool"], call["arguments"], step=call["step"],
                        description=call["description"], source="proactive", original_context=context,
                        done_text=call["done_text"],
                    ))
                except ValueError as exc:
                    raise SuggestionError(503, f"Sending isn't available right now ({exc}).") from exc
            elif not hasattr(tasks, "create_task"):
                raise SuggestionError(503, "tasks are not available yet")
            else:
                created = await _maybe_await(
                    tasks.create_task(self.task_prompt(suggestion), source="proactive", original_context=context)
                )
            if isinstance(created, dict):
                task_id = created.get("task_id") or created.get("id")
            elif isinstance(created, str):
                task_id = created
            else:
                task_id = getattr(created, "task_id", None)
        payload = {**payload, "status": "approved" if action == "approve" else "dismissed", "task_id": task_id}
        await self.app.notifications.update_payload(notification_id, payload)
        await self.app.notifications.mark_read(notification_id)
        await self.app.store.execute(
            "UPDATE proactive_suggestions SET status = ?, task_id = ?, actioned_at = ? WHERE notification_id = ?",
            (payload["status"], task_id, _iso(datetime.now(UTC)), notification_id),
        )
        await self.record_feedback(stype, action == "approve")
        return {"ok": True, "task_id": task_id} if action == "approve" else {"ok": True}

    # ------------------------------------------------------------------ status
    async def status(self) -> dict:
        now = datetime.now(UTC)
        rows = {
            r["source"]: dict(r)
            for r in await self.app.store.fetchall("SELECT * FROM proactive_sources")
        }
        sources = []
        for source in self.cfg.sources:
            r = rows.get(source) or {}
            sources.append(
                {
                    "source": source, "connected": await self._is_connected(source),
                    "last_poll_at": r.get("last_poll_at"), "last_error": r.get("last_error"),
                    "feed_active": await self._feed_active(source),
                }
            )
        n = await self.app.store.fetchone(
            "SELECT COUNT(*) AS n FROM proactive_suggestions WHERE created_at >= ?"
            " AND status NOT IN ('expired', 'held', 'dropped', 'replaced')",
            (self._local_midnight_iso(now),),
        )
        held = await self.app.store.fetchone("SELECT COUNT(*) AS n FROM proactive_suggestions WHERE status = 'held'")
        return {
            "enabled": self.cfg.enabled,
            "last_poll_at": {s["source"]: s["last_poll_at"] for s in sources},
            "sources": sources,
            "suggestions_today": int(n["n"]) if n else 0,
            "held_for_brief": int(held["n"]) if held else 0,
            "quiet_now": self._quiet(now),
            "heartbeat_minutes": self.cfg.heartbeat_minutes,
            "followups": {
                "enabled": bool(self.cfg.enabled and self.cfg.followups.enabled),
                "last_run_at": await self.app.store.get_meta(FOLLOWUP_META),
            },
        }

    def _local_midnight_iso(self, now: datetime) -> str:
        tz = resolve_tz(self.app.config.assistant.timezone)
        return _iso(now.astimezone(tz).replace(hour=0, minute=0, second=0, microsecond=0))

    # ------------------------------------------------------------------ heartbeat
    async def heartbeats_today(self, now: datetime) -> int:
        row = await self.app.store.fetchone(
            "SELECT COUNT(*) AS n FROM proactive_suggestions WHERE source = 'heartbeat' AND created_at >= ?"
            " AND status != 'dropped'",
            (self._local_midnight_iso(now),),
        )
        return int(row["n"]) if row else 0

    async def _upcoming_events(self, now: datetime, hours: int = 12, limit: int = 8) -> list[dict]:
        tz = resolve_tz(self.app.config.assistant.timezone)
        rows = await self.app.store.fetchall(
            "SELECT item FROM proactive_seen WHERE source = 'gcalendar' AND starts_at >= ? AND starts_at <= ? ORDER BY starts_at",
            (_iso(now), _iso(now + timedelta(hours=hours))),
        )
        candidates: list[dict] = []
        for r in rows:
            with contextlib.suppress(Exception):
                it = json.loads(r["item"])
                if isinstance(it, dict) and str(it.get("status", "")).lower() != "cancelled" and not it.get("declined"):
                    candidates.append(it)
        series_ids = {str(it["id"]) for it in candidates if it.get("id") and not it.get("recurring_event_id")}
        overridden: set[tuple[str, str]] = set()
        if series_ids:
            exc_rows = await self.app.store.fetchall(
                "SELECT item FROM proactive_seen WHERE source = 'gcalendar' AND item LIKE '%\"recurring_event_id\"%'"
            )
            for r in exc_rows:
                with contextlib.suppress(Exception):
                    ex = json.loads(r["item"])
                    if not isinstance(ex, dict):
                        continue
                    rid = ex.get("recurring_event_id")
                    if not rid or str(rid) not in series_ids:
                        continue
                    slot = _event_slot_key(ex.get("original_start"), tz) or _slot_from_instance_id(ex.get("id"))
                    if slot is not None:
                        overridden.add((str(rid), slot))
        upcoming = []
        for it in candidates:
            if it.get("id") and not it.get("recurring_event_id"):
                slot = _event_slot_key(it.get("start"), tz)
                if slot is not None and (str(it["id"]), slot) in overridden:
                    continue
            keys = ("summary", "start", "end", "all_day", "location", "attendees", "meet_link")
            ev = {k: it.get(k) for k in keys if it.get(k)}
            if isinstance(ev.get("attendees"), list):
                ev["attendees"] = [
                    (a.get("email") if isinstance(a, dict) else str(a)) for a in ev["attendees"][:6]
                ]
            upcoming.append(ev)
            if len(upcoming) >= limit:
                break
        return upcoming

    async def heartbeat(self, now: datetime | None = None) -> dict | None:
        """Periodic check-in with no trigger (OpenClaw-style). Gathers a compact picture of the user's day;
        the model answers NO_REPLY unless one nudge is worth an interruption. Skipped during quiet hours
        (nudges are about now, so they are not held) and after ``heartbeat_daily_cap`` check-in suggestions."""
        now = now or datetime.now(UTC)
        if self._quiet(now):
            return None
        if await self.heartbeats_today(now) >= self.cfg.heartbeat_daily_cap:
            return None
        upcoming = await self._upcoming_events(now)
        attention = [
            {"name": t.get("name"), "status": t.get("status"), "description": (t.get("description") or "")[:200]}
            for t in await self._task_list()
            if t.get("status") in ATTENTION_STATUSES
        ][:8]
        expiring = []
        if self.app.memory is not None:
            with contextlib.suppress(Exception):
                expiring = [
                    {"fact": f["content"], "expires_at": f["expires_at"]}
                    for f in await self.app.memory.expiring_soon(timedelta(days=1))
                ][:8]
        over_soon = []
        if self.app.memory is not None:
            with contextlib.suppress(Exception):
                over_soon = [
                    {"fact": f["content"], "act_until": f["act_until"]}
                    for f in await self.app.memory.over_soon(timedelta(days=1))
                ][:8]
        if not (upcoming or attention or expiring or over_soon):
            return None
        recent_desc = await self._recent_descriptions(now)
        situation: dict[str, Any] = {
            "user": self._user_block(now),
            "upcoming_events_next_12h": upcoming,
            "tasks_needing_attention": attention,
            "short_term_memories_expiring_within_24h": expiring,
            "memories_to_act_on_within_24h": over_soon,
            "suggestions_already_made_last_24h": recent_desc,
            "user_preferences": await self.preference_scores(),
        }
        focus = " ".join(
            [str(e.get("summary") or "") for e in upcoming] + [str(t.get("name") or "") for t in attention]
        )
        about = await self._user_model_context(f"What matters to the user this {part_of_day(now.astimezone(resolve_tz(self.app.config.assistant.timezone)))}: {focus}")
        if about:
            situation["about_the_user"] = about
        try:
            text = await self.app.llm.complete_text(
                "fast",
                [
                    {"role": "system", "content": prompts.HEARTBEAT_SYSTEM},
                    {"role": "user", "content": json.dumps(situation, default=str, ensure_ascii=False)},
                ],
            )
        except Exception as exc:
            log.warning("heartbeat failed: %s", exc)
            return None
        text = (text or "").strip()
        if not text or text.strip("`\"' .").upper().startswith("NO_REPLY") or (len(text) < 40 and "NO_REPLY" in text.upper()):
            return None
        try:
            parsed = parse_json_loose(text)
        except ValueError:
            return None
        if not isinstance(parsed, dict) or parsed.get("actionable") is False:
            return None
        parsed.setdefault("actionable", True)
        desc = " ".join(str(parsed.get("suggestion_description") or "").split())
        if not desc or any(similar(desc, d) for d in recent_desc):
            return None
        return await self.handle_reasoner_result(
            parsed, source="heartbeat", event_type="heartbeat",
            item={"id": f"heartbeat:{now.strftime('%Y%m%d%H%M')}", "summary": "Periodic check-in"},
            context={"universal_search_results": situation}, now=now,
        )
