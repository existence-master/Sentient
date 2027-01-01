"""A run or background helper that loses the internet or its model waits and carries on (#669)."""

from __future__ import annotations

import asyncio

import pytest

from sentient.agent import patience
from sentient.llm.provider import ProviderError, ProviderFailed, StreamChunk
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool
from tests.conftest import FakeProvider, tool_call
from tests.tasks.conftest import RESULT

AWAY = ("away", "the internet")
LOST = "Sentient couldn't reach OpenRouter. Check your internet connection and try again."


class Flaky(FakeProvider):
    """``down``: how many calls of the executor fail, counted from its call number ``at``. ``partly``: what it wrote
    before it was cut off."""

    def __init__(self, *args, at: int = 1, down: int = 2, wait=AWAY, partly: str = "", role: str = "executor", **kw):
        super().__init__(*args, **kw)
        self.at, self.down, self.wait, self.partly, self.role, self.n = at, down, wait, partly, role, 0

    async def stream(self, role, messages, tools=None, *, model=None):
        if role == self.role:
            self.n += 1
            if self.at <= self.n < self.at + self.down:
                if self.partly:
                    yield StreamChunk(text=self.partly)
                raise ProviderFailed(LOST).waiting(self.wait)
        async for chunk in super().stream(role, messages, tools, model=model):
            yield chunk


@pytest.fixture
def skipped(skip_clock, monkeypatch):
    monkeypatch.setattr(patience, "sleep", skip_clock.sleep)
    return skip_clock


@pytest.fixture
def ran():
    return []


async def start(make_app, llm, ran: list[str]):
    @tool("count_up", risk=Risk.write, internal=True)
    async def count_up(ctx: ToolContext, step: str) -> dict:
        """Do one step."""
        ran.append(step)
        return {"ok": step}

    class Counter(ToolPlugin):
        id, display_name, tools = "counter", "Counter", [count_up]

    app = await make_app(llm)
    app.registry.register(Counter())
    return app, await new_task(app)


async def new_task(app) -> str:
    now = app.tasks.now_iso()
    task_id = await app.tasks.repo.insert_task({
        "name": "Count", "description": "Count to two", "status": "approval_pending", "created_at": now, "updated_at": now,
        "schedule": {"type": "once", "run_at": None}, "plan": [{"tool": "counter", "description": "Count"}],
    })
    await app.tasks.approve(task_id)
    return task_id


async def finished(app, task_id: str) -> dict:
    """Not ``drain``: its own time limit would pass while the run waits."""
    for _ in range(2000):
        runs = (await app.tasks.get(task_id))["runs"]
        if runs and runs[-1]["status"] != "processing":
            break
        await asyncio.sleep(0.01)
    await app.tasks.drain()
    return (await app.tasks.get(task_id))["runs"][-1]


def said(run: dict) -> list[str]:
    return [u["message"].get("content") for u in run["progress_updates"] if isinstance(u["message"], dict)]


STEPS = [[tool_call("count_up", step="one")], [tool_call("count_up", step="two")], "Counted to two."]


@pytest.mark.parametrize("partly", ["", "I will now count to"])
async def test_it_carries_on_where_it_was_and_does_nothing_twice(make_app, config, skipped, ran, partly):
    config.tasks.run_timeout_minutes = 1  # far less than it waits
    llm = Flaky(at=2, down=12, partly=partly, replies=list(STEPS), json_replies=[dict(RESULT)])
    app, task_id = await start(make_app, llm, ran)
    run = await finished(app, task_id)
    assert run["status"] == "completed", run["error"]
    assert ran == ["one", "two"] and skipped.skipped > 30 * 60
    lines = said(run)
    assert lines.count("Waiting for the internet. I'll carry on from here when it answers again.") == 1
    assert lines.count("The model answers again. Carrying on.") == 1
    assert not any("I will now count to" in str(x) for x in lines)
    used = (await app.tasks.repo.get_run(run["run_id"]))["limits"]["used"]
    assert used["steps"] == 3 and used["seconds"] < 60  # neither the failed calls nor the wait


async def test_a_run_stopped_during_the_wait_leaves_the_failed_call_out(make_app, skipped, ran, monkeypatch):
    """Stopped then, or Sentient was closed: the step it goes on with isn't used up yet."""
    stopping: list = []

    async def sleep(seconds: float) -> None:
        if not stopping and ran:
            run_id = (await app.tasks.get(task_id))["runs"][-1]["run_id"]
            stopping.append(asyncio.ensure_future(app.tasks.cancel_run(task_id, run_id)))
        await skipped.sleep(seconds)

    monkeypatch.setattr(patience, "sleep", sleep)
    app, task_id = await start(make_app, Flaky(at=2, down=10_000, replies=list(STEPS)), ran)
    run = await finished(app, task_id)
    assert stopping and run["status"] == "cancelled" and ran == ["one"]
    assert (await app.tasks.repo.get_run(run["run_id"]))["limits"]["used"]["steps"] == 1


async def test_it_gives_up_in_the_end_and_says_why(make_app, config, skipped, ran):
    config.tasks.wait_for_model_hours = 2
    llm = Flaky(at=2, down=10_000, replies=list(STEPS))
    app, task_id = await start(make_app, llm, ran)
    run = await finished(app, task_id)
    assert run["status"] == "error" and run["error"] == f"Executor agent failed: {LOST}"
    assert ran == ["one"] and 7190 <= skipped.skipped < 7300


async def test_a_provider_with_trouble_of_its_own_gets_half_an_hour(make_app, skipped, ran):
    llm = Flaky(down=10_000, wait=("busy", "OpenRouter"), replies=list(STEPS))
    app, task_id = await start(make_app, llm, ran)
    run = await finished(app, task_id)
    assert run["status"] == "error" and 1790 <= skipped.skipped < 1900
    assert any("Waiting for OpenRouter." in str(x) for x in said(run))


@pytest.mark.parametrize("off", [True, False])
async def test_what_the_user_has_to_fix_is_said_at_once(make_app, config, skipped, ran, off):
    """A wrong key, or waiting turned off."""
    config.tasks.wait_for_model_hours = 0 if off else 12
    llm = Flaky(down=10_000, wait=AWAY if off else (None, ""), replies=list(STEPS))
    app, task_id = await start(make_app, llm, ran)
    run = await finished(app, task_id)
    assert run["status"] == "error" and llm.n == 1 and skipped.skipped == 0


async def waiting(app, task_id: str) -> dict:
    for _ in range(400):
        run = (await app.tasks.get(task_id))["runs"]
        if run and any("Waiting for" in str(x) for x in said(run[-1])):
            return run[-1]
        await asyncio.sleep(0.02)
    raise AssertionError("it never waited")


async def test_pause_and_stop_work_while_it_waits(make_app, ran):
    llm = Flaky(at=2, down=10_000, replies=list(STEPS))
    app, task_id = await start(make_app, llm, ran)
    run = await waiting(app, task_id)
    await app.tasks.update(task_id, {"enabled": False})
    await asyncio.wait_for(app.tasks.drain(), 5)
    llm.down = 0
    llm.json_replies = [dict(RESULT)]
    await app.tasks.update(task_id, {"enabled": True})
    run = await finished(app, task_id)
    assert run["status"] == "completed" and ran == ["one", "two"]

    llm.at, llm.down, llm.replies = llm.n + 1, 10_000, list(STEPS)
    again = await new_task(app)
    run = await waiting(app, again)
    await app.tasks.cancel_run(again, run["run_id"])
    await asyncio.wait_for(app.tasks.drain(), 5)
    assert (await app.tasks.get(again))["runs"][-1]["status"] == "cancelled"


@pytest.mark.parametrize("background", [True, False])
async def test_only_a_background_helper_waits(make_app, skipped, background):
    llm = Flaky(down=15, replies=["Found it."])
    app = await make_app(llm)
    llm.role = app.config.subagents.role
    app.config.subagents.timeout_minutes = 1
    sid = await app.store.create_session(channel="desktop")
    sub = (await app.subagents.delegate("Look it up", session_id=sid, background=background))["subagent_id"]
    for _ in range(400):
        row = await app.subagents.get(sub)
        if row["status"] != "running":
            break
        await asyncio.sleep(0.02)
    if background:
        assert row["status"] == "completed" and row["summary"] == "Found it." and skipped.skipped > 40 * 60
    else:  # a chat reply waits for this one: it hears about it instead
        assert row["status"] == "error" and row["error"] == LOST and skipped.skipped == 0


def test_the_loop_needs_no_patience_to_raise():
    assert ProviderError("x").wait is None
