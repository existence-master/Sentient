"""A task run that resumes after a restart finishes the helpers it was waiting on (#577)."""

from __future__ import annotations

import asyncio
import json

import pytest

from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool
from tests.conftest import FakeProvider, tool_call
from tests.tasks.conftest import RESULT


def _slow(busy: asyncio.Event, used: list[str]) -> ToolPlugin:
    @tool("slow_look", risk=Risk.read)
    async def slow_look(ctx: ToolContext) -> str:
        """Look slowly."""
        used.append("look")
        if len(used) == 2:
            busy.set()
            await asyncio.sleep(60)
        return "three hotels"

    class P(ToolPlugin):
        id = "slow"
        display_name = "Slow"
        tools = [slow_look]

    return P()


async def _run_cut_off(make_app, db: str) -> tuple[str, str, list[str], asyncio.Event]:
    busy, used = asyncio.Event(), []
    llm = FakeProvider(replies=[
        [tool_call("current_datetime")],                                           # the run's first step
        [tool_call("delegate_task", goal="Find hotels", tools=["slow_look"])],     # it waits on a helper
        [tool_call("slow_look")], [tool_call("slow_look")],                        # which is cut off in its second step
    ])
    app = await make_app(llm, db_name=db)
    app.registry.register(_slow(busy, used))
    now = app.tasks.now_iso()
    task_id = await app.tasks.repo.insert_task({
        "name": "Hotels", "description": "Find hotels", "status": "approval_pending", "schedule": {"type": "once"},
        "plan": [{"tool": "time", "description": "Date"}, {"tool": "subagents", "description": "Ask a helper"}],
        "created_at": now, "updated_at": now,
    })
    await app.tasks.approve(task_id)
    await asyncio.wait_for(busy.wait(), 10)
    [run] = (await app.tasks.get(task_id))["runs"]
    await app.stop()
    return task_id, run["run_id"], used, busy


async def test_the_run_reads_its_helpers_finished_work(make_app):
    task_id, run_id, used, busy = await _run_cut_off(make_app, "helper-run.db")
    llm = FakeProvider(replies=["Three hotels: A, B, C.", "I found three hotels."], json_replies=[dict(RESULT)])
    app = await make_app(llm, db_name="helper-run.db")
    app.registry.register(_slow(busy, used))
    [helper] = await app.store.fetchall("SELECT * FROM subagents")
    assert helper["run_id"] == run_id and helper["state"]
    assert (await app.subagents.get(helper["id"]))["can_resume"] is False  # with its run, never by hand
    report = await app.tasks.recover_interrupted()
    await app.tasks.drain()
    assert report["resumed"] == [run_id]
    task = await app.tasks.get(task_id)
    assert task["status"] == "completed", task["runs"][-1]["error"]
    assert used == ["look", "look"]
    [helper] = await app.store.fetchall("SELECT * FROM subagents")  # the same one, not a second
    assert helper["status"] == "completed" and helper["state"] is None

    helper_call, run_call = [c for c in llm.calls if not c.get("json")][:2]
    assert "Find hotels" in helper_call["messages"][1]["content"] and "three hotels" in helper_call["messages"][3]["content"]
    asked, answer = run_call["messages"][-3:-1]
    assert json.loads(asked["tool_calls"][0]["function"]["arguments"])["goal"] == "Find hotels"
    assert "Three hotels: A, B, C." in answer["content"] and answer["name"] == "delegate_task"


async def test_a_run_that_is_not_resumed_leaves_nothing_behind(make_app):
    _, run_id, _, _ = await _run_cut_off(make_app, "helper-lost.db")
    app = await make_app(FakeProvider(), db_name="helper-lost.db")
    await app.store.execute("UPDATE task_runs SET status = 'error' WHERE id = ?", (run_id,))
    await app.subagents.start()
    [helper] = await app.store.fetchall("SELECT * FROM subagents")
    assert helper["status"] == "error" and helper["state"] is None and helper["messages"] is None


async def test_a_run_waiting_for_an_answer_keeps_its_helpers_work(make_app):
    """The helper works in the background while the run asks the user something, and then Sentient restarts."""
    _, run_id, used, busy = await _run_cut_off(make_app, "helper-waits.db")
    app = await make_app(FakeProvider(replies=["Three hotels: A, B, C."]), db_name="helper-waits.db")
    app.registry.register(_slow(busy, used))
    await app.store.execute("UPDATE subagents SET status = 'running', background = 1")
    await app.store.execute("UPDATE task_runs SET status = 'waiting_for_user' WHERE id = ?", (run_id,))
    await app.subagents.start()
    [helper] = await app.store.fetchall("SELECT * FROM subagents")
    assert helper["status"] == "error" and helper["state"] and helper["messages"]
    assert await app.subagents.finish_for_run(run_id, checkpoint=[]) == []  # the run goes on, and so does the helper
    async with asyncio.timeout(10):
        while (await app.subagents.get(helper["id"]))["status"] != "completed":
            await asyncio.sleep(0.02)


@pytest.mark.parametrize("status, error", [("error", "The model stopped answering."), ("cancelled", None)])
async def test_a_failure_the_run_had_no_time_to_save_is_told(make_app, status, error):
    _, run_id, _, _ = await _run_cut_off(make_app, "helper-failed.db")
    app = await make_app(FakeProvider(), db_name="helper-failed.db")
    await app.store.execute("UPDATE subagents SET status = ?, error = ?, state = NULL, messages = NULL", (status, error))
    saved = (await app.tasks.repo.get_run(run_id))["messages"]
    _, answer = await app.subagents.finish_for_run(run_id, checkpoint=saved)
    assert json.loads(answer["content"])["status"] == status and (error or "") in answer["content"]


async def test_a_report_the_run_had_no_time_to_save_is_not_asked_for_again(make_app):
    """The helper was done, then Sentient closed before the run saved what it said."""
    _, run_id, _, _ = await _run_cut_off(make_app, "helper-done.db")
    app = await make_app(FakeProvider(), db_name="helper-done.db")
    await app.store.execute("UPDATE subagents SET status = 'completed', error = NULL, state = NULL, messages = NULL,"
                            " summary = 'Hotels A and B.'")
    saved = (await app.tasks.repo.get_run(run_id))["messages"]
    asked, answer = await app.subagents.finish_for_run(run_id, checkpoint=saved)
    assert "Hotels A and B." in answer["content"] and asked["tool_calls"][0]["id"] == answer["tool_call_id"]
    assert await app.subagents.finish_for_run(run_id, checkpoint=[*saved, asked, answer]) == []  # once it is saved
