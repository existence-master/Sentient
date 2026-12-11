from datetime import timedelta
from unittest.mock import AsyncMock

from sentient.tasks import wake
from sentient.tasks.executor import generate_result, normalize_result
from sentient.tasks.schedule import iso, normalize_schedule
from tests.conftest import FakeProvider


def test_wake_opt_in_only_applies_to_timed_desktop_schedules():
    timed = {"type": "once", "run_at": "2026-09-15T09:00", "wake_computer": True}
    assert normalize_schedule(timed, "UTC", allow_wake=True)["wake_computer"] is True
    interval = {"type": "recurring", "frequency": "interval", "interval_minutes": 15, "wake_computer": True}
    assert normalize_schedule(interval, "UTC", allow_wake=True)["wake_computer"] is True
    assert "wake_computer" not in normalize_schedule(timed, "UTC")
    for schedule in (
        {**timed, "run_at": None},
        {**timed, "wake_computer": "true"},
        {"type": "triggered", "source": "gmail", "event": "new_email", "wake_computer": True},
    ):
        assert "wake_computer" not in normalize_schedule(schedule, "UTC", allow_wake=True)


async def test_wake_tracks_next_enabled_task_and_recovers_pending_alarm(make_app, clock, monkeypatch):
    app = await make_app(clock=clock)
    service = app.tasks
    timer = service.wake
    register, remove = AsyncMock(), AsyncMock()
    monkeypatch.setattr(timer, "_register", register)
    monkeypatch.setattr(timer, "_remove", remove)
    now = service.now_iso()

    async def add(name, delay, opt_in=True):
        task_id = await service.repo.insert_task(
            {"name": name, "status": "pending", "created_at": now, "updated_at": now},
        )
        due = clock.dt + timedelta(hours=delay)
        await service.update(task_id, {"schedule": {"type": "once", "run_at": iso(due), "wake_computer": opt_in}},
                             allow_wake=True)
        return task_id, due

    await add("Ordinary task", 1, opt_in=False)
    first, due = await add("Wake task", 2)
    later, later_due = await add("Another wake task", 3)
    await timer.sync()
    register.assert_awaited_once_with(due - wake.LEAD)
    await timer.sync()
    assert register.await_count == 1

    await service.update(first, {"enabled": False})
    await timer.sync()
    remove.assert_awaited_once()
    register.assert_awaited_with(later_due - wake.LEAD)

    await service.delete(later)
    await timer.sync()
    assert remove.await_count == 2
    assert await app.store.get_meta(wake.WAKE_KEY) == ""

    # A previous process wrote its intent before it stopped. The next process clears that owned alarm.
    await app.store.set_meta(wake.WAKE_KEY, iso(later_due - wake.LEAD))
    await timer.sync(cancel=True)
    assert remove.await_count == 3
    assert await app.store.get_meta(wake.WAKE_KEY) == ""


async def test_mac_wake_changes_only_this_profiles_power_events(make_app, clock, monkeypatch):
    app = await make_app(clock=clock)
    timer = app.tasks.wake
    monkeypatch.setattr(timer, "platform", "macos")
    listing = (
        "[0] wake at 09/15/2026 08:59:00 by 'another.app'\n"
        f"[1] wake at 09/15/2026 09:59:00 by '{timer.name}'\n"
        f"[2] shutdown at 09/15/2026 10:59:00 by '{timer.name}'\n"
    )
    command = AsyncMock(side_effect=[listing, "", ""])
    monkeypatch.setattr(wake, "_command", command)

    await timer._remove()
    command.assert_awaited_with("/usr/bin/sudo", "-n", "/usr/bin/pmset", "schedule", "cancel", "wake",
                                "09/15/26 09:59:00", timer.name)
    when = clock.dt + timedelta(hours=4)
    await timer._register(when)
    command.assert_awaited_with("/usr/bin/sudo", "-n", "/usr/bin/pmset", "schedule", "wake",
                                when.astimezone().strftime("%m/%d/%y %H:%M:%S"), timer.name)
    assert command.await_count == 3


async def test_windows_uses_a_one_time_wake_trigger(make_app, clock, monkeypatch):
    app = await make_app(clock=clock)
    timer = app.tasks.wake
    monkeypatch.setattr(timer, "platform", "windows")
    powershell = AsyncMock()
    monkeypatch.setattr(timer, "_powershell", powershell)
    when = clock.dt + timedelta(minutes=14)
    await timer._register(when)
    command = powershell.call_args.args[0]
    assert "-Once" in command and "-WakeToRun" in command
    assert when.isoformat(timespec="seconds") in command
    assert timer.name in command and "Start-Sleep" in command

    await timer._remove()
    command = powershell.call_args.args[0]
    assert f"-TaskName '{timer.name}' -Confirm:$false" in command


async def test_failed_registration_reports_once_and_retries_a_short_notice_wake(make_app, clock, monkeypatch):
    app = await make_app(clock=clock)
    service = app.tasks
    timer = service.wake
    monkeypatch.setattr(timer, "platform", "windows")
    register = AsyncMock(side_effect=[OSError("permission denied"), OSError("permission denied"), None])
    monkeypatch.setattr(timer, "_register", register)
    monkeypatch.setattr(timer, "_remove", AsyncMock())
    now = service.now_iso()
    due = clock.dt + timedelta(seconds=45)
    await service.repo.insert_task({
        "name": "Short notice task", "status": "pending", "created_at": now, "updated_at": now,
        "next_execution_at": iso(due),
        "schedule": {"type": "once", "run_at": iso(due), "wake_computer": True},
    })

    await timer.sync()
    await timer.sync()
    notices = await app.notifications.list()
    assert [notice["title"] for notice in notices] == ["Wake timer unavailable"]
    await timer.sync()
    await timer.sync()
    assert register.await_count == 3
    register.assert_awaited_with(due)


async def test_completed_report_keeps_not_verified_and_explicit_skips(make_app):
    reason = "South feed did not open (HTTP 503)."
    skipped = "A step was skipped at your request: reconciliation was unavailable"
    model = FakeProvider(json_replies=[{
        "summary": "North was confirmed.",
        "not_verified": [reason, reason.upper(), "", {"invented": True}, "The prior count of 15 was assumed."],
    }])
    app = await make_app(model)
    service = app.tasks
    now = service.now_iso()
    task_id = await service.repo.insert_task(
        {"name": "Inventory recap", "status": "processing", "created_at": now, "updated_at": now},
    )
    run_id = await service.repo.insert_run(task_id, now=now)
    await service.progress(task_id, run_id, {"type": "info", "content": "Step skipped", "not_verified": skipped})
    await service._finish_run(task_id, run_id, "completed", error=None)

    result = (await service.get(task_id))["runs"][0]["result"]
    assert result["not_verified"] == [skipped, reason, "The prior count of 15 was assumed."]
    assert "not_verified" in model.calls[-1]["messages"][0]["content"]
    assert normalize_result({"not_verified": "wrong shape"}, "Legacy summary")["not_verified"] == []

    # Keep explicit execution evidence even if the model leaves out the list.
    model.json_replies.append({"summary": "Partial result."})
    regenerated = await generate_result(service, {"name": "Inventory recap"}, run_id)
    assert regenerated["not_verified"] == [skipped]
