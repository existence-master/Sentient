"""Register the next opted-in run with the operating system's wake scheduler."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from sentient import paths
from sentient.tasks.schedule import iso, parse_iso

if TYPE_CHECKING:
    from sentient.tasks.service import TaskService

log = logging.getLogger(__name__)
LEAD = timedelta(minutes=1)
WAKE_KEY = "tasks.wake_alarm"


async def _command(*args: str) -> str:
    process = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout=8)
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    text = output.decode(errors="replace").strip()
    if process.returncode != 0:
        raise OSError(text or f"{args[0]} exited with status {process.returncode}")
    return text


class TaskWake:
    platform = {"darwin": "macos", "win32": "windows"}.get(sys.platform)

    def __init__(self, tasks: TaskService):
        self.tasks = tasks
        profile = hashlib.sha256(os.fsencode(paths.home().resolve())).hexdigest()[:16]
        self.name = f"com.sentient.taskwake.{profile}"
        self._lock = asyncio.Lock()
        self.changed = asyncio.Event()
        self._armed: datetime | None = None
        self._warning: tuple[str, str] | None = None
        self._hold: asyncio.subprocess.Process | None = None
        self._held_until: datetime | None = None

    async def run(self, interval: int) -> None:
        while True:
            self.changed.clear()
            try:
                await self.sync()
            except Exception:
                log.exception("could not sync the task wake timer")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.changed.wait(), timeout=interval)

    async def sync(self, *, cancel: bool = False) -> None:
        async with self._lock:
            await self._sync(cancel=cancel or self.tasks.app.stopped)

    async def _sync(self, *, cancel: bool) -> None:
        app = self.tasks.app
        now = self.tasks.now()
        saved = parse_iso(await app.store.get_meta(WAKE_KEY))
        name = ""
        desired = when = None
        if cancel:
            await self._release_hold()
        else:
            row = await self.tasks.repo.next_wake(iso(now) or "")
            if row and (due := parse_iso(row["next_execution_at"])):
                name = row["name"]
                desired = due - LEAD
                # With less than a minute left, the due time is the last useful time to request a wake.
                when = desired if desired > now else due
                if desired <= now and self.platform == "macos":
                    await self._hold_until_due(now, due)
        if desired == saved == self._armed:
            return
        try:
            if saved:
                # Also handles crashes after registration but before the process marked the alarm armed.
                await self._remove()
                await app.store.set_meta(WAKE_KEY, "")
                self._armed = None
            if desired and when:
                await app.store.set_meta(WAKE_KEY, iso(desired) or "")
                await self._register(when)
                self._armed = desired
        except (OSError, TimeoutError) as exc:
            log.debug("could not reconcile task wake alarm: %s", exc)
            warning = (name, "set" if desired else "clear")
            if warning != self._warning:
                self._warning = warning
                message = (
                    f"Sentient could not set a wake timer for {name}. Check the operating system's wake permissions. "
                    "The task still follows its missed-run setting."
                    if desired else "Sentient could not clear its wake timer. Check the operating system's wake permissions."
                )
                await app.notify("task", message, title="Wake timer unavailable")
            return
        self._warning = None

    async def _hold_until_due(self, now: datetime, due: datetime) -> None:
        until = due + timedelta(seconds=self.tasks.app.config.tasks.tick_seconds + 5)
        if self._hold is None or self._hold.returncode is not None or self._held_until is None or until > self._held_until:
            await self._release_hold()
            seconds = max(1, int((until - now).total_seconds()))
            try:
                self._hold = await asyncio.create_subprocess_exec(
                    "/usr/bin/caffeinate", "-i", "-t", str(seconds),
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                )
                self._held_until = until
            except OSError as exc:
                log.debug("could not hold the system awake for its scheduled run: %s", exc)

    async def _release_hold(self) -> None:
        if self._hold is not None and self._hold.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._hold.terminate()
            await self._hold.wait()
        self._hold = None
        self._held_until = None

    async def _register(self, when: datetime) -> None:
        if self.platform == "macos":
            local_time = when.astimezone().strftime("%m/%d/%y %H:%M:%S")
            await _command("/usr/bin/sudo", "-n", "/usr/bin/pmset", "schedule", "wake", local_time, self.name)
        elif self.platform == "windows":
            start = when.astimezone(UTC).isoformat(timespec="seconds")
            hold_seconds = int(LEAD.total_seconds()) + self.tasks.app.config.tasks.tick_seconds + 5
            # Windows keeps the system awake while this action is running. It never executes the Sentient task.
            await self._powershell(
                "$user=[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value; "
                "$principal=New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive; "
                f"$trigger=New-ScheduledTaskTrigger -Once -At ([DateTimeOffset]::Parse('{start}')).LocalDateTime; "
                f"$trigger.StartBoundary='{start}'; "
                "$action=New-ScheduledTaskAction -Execute (Join-Path $PSHOME 'powershell.exe') "
                f"-Argument '-NoProfile -NonInteractive -WindowStyle Hidden -Command Start-Sleep -Seconds {hold_seconds}'; "
                "$settings=New-ScheduledTaskSettingsSet -WakeToRun; "
                f"Register-ScheduledTask -TaskName '{self.name}' -Principal $principal -Trigger $trigger "
                "-Action $action -Settings $settings -Force | Out-Null"
            )

    async def _remove(self) -> None:
        if self.platform == "macos":
            # The listing uses the Mac's current time zone. Cancel by the listed time and this profile's owner.
            scheduled = await _command("/usr/bin/pmset", "-g", "sched")
            pattern = (
                rf"\bwake at (\d{{2}}/\d{{2}}/)(?:\d{{2}})?(\d{{2}} \d{{2}}:\d{{2}}:\d{{2}})"
                rf" by '{re.escape(self.name)}'"
            )
            for month_day, year_time in dict.fromkeys(re.findall(pattern, scheduled)):
                await _command("/usr/bin/sudo", "-n", "/usr/bin/pmset", "schedule", "cancel", "wake",
                               month_day + year_time, self.name)
        elif self.platform == "windows":
            await self._powershell(
                f"if (Get-ScheduledTask -TaskPath '\\' -TaskName '{self.name}' -ErrorAction SilentlyContinue) {{ "
                f"Unregister-ScheduledTask -TaskPath '\\' -TaskName '{self.name}' -Confirm:$false }}"
            )

    async def _powershell(self, script: str) -> None:
        exe = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        await _command(str(exe), "-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference='Stop'; " + script)
