"""Helpers carry on after a restart (#577)."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from sentient.agent.subagents import INTERRUPTED_EVENT, RESUME_NOTE, UNKNOWN_OUTCOME, CannotCarryOn
from sentient.app import SentientApp
from sentient.gateway.app import create_app
from sentient.tools.base import MEMORY_TOOLS, Risk, ToolContext, tool
from tests.conftest import FakeProvider, tool_call
from tests.test_subagents import make_plugin, start


def desk():
    """Tools that note each use: one that finishes, and a look-up and a change that hang until the engine closes."""
    used: list[str] = []
    busy = asyncio.Event()

    @tool("jot", risk=Risk.write, internal=True)
    async def jot(ctx: ToolContext, text: str) -> dict:
        """Write a line down."""
        used.append(f"jot {text}")
        return {"ok": True, "line": text}

    @tool("slow_change", risk=Risk.write, internal=True)
    async def slow_change(ctx: ToolContext) -> dict:
        """Change something slowly."""
        used.append("slow_change")
        busy.set()
        await asyncio.sleep(60)
        return {"ok": True}

    @tool("slow_look", risk=Risk.read, untrusted_output=False)
    async def slow_look(ctx: ToolContext) -> dict:
        """Look something up slowly."""
        used.append("slow_look")
        busy.set()
        await asyncio.sleep(60)
        return {"found": "nothing"}

    return used, busy, make_plugin("desk", jot, slow_change, slow_look)


async def cut_off(config, home, name: str, slow: str = "slow_change", **delegate):
    """A background helper that finished one step and was in the middle of ``slow`` when the engine closed."""
    used, busy, plugin = desk()
    s = await start(config, home, FakeProvider(replies=[[tool_call("jot", text="one")], [tool_call(slow)]]), name)
    s.registry.register(plugin)
    sid = await s.store.create_session(channel="cli")
    out = await s.subagents.delegate("Plan the trip", session_id=sid, background=True, tools=["desk"], **delegate)
    await asyncio.wait_for(busy.wait(), 5)
    await s.stop()
    return sid, out["subagent_id"], used, plugin


async def finished(s, sub_id: str) -> dict:
    for _ in range(200):
        sub = await s.subagents.get(sub_id)
        if sub["status"] != "running" and not s.subagents.is_running(sub_id):
            return sub
        await asyncio.sleep(0.02)
    raise AssertionError(f"still {sub['status']}")


async def test_a_helper_carries_on_and_repeats_no_finished_step(config, isolated_home):
    sid, sub_id, used, plugin = await cut_off(config, isolated_home, "carry")
    llm = FakeProvider(replies=["The trip is planned."])
    s = await start(config, isolated_home, llm, "carry")
    try:
        s.registry.register(plugin)
        sub = await s.subagents.get(sub_id)
        assert sub["status"] == "error" and "restarted" in sub["error"] and sub["can_resume"] and sub["tool_calls"] == 2
        [note] = [n for n in await s.notifications.list() if (n["payload"] or {}).get("event") == INTERRUPTED_EVENT]
        assert note["payload"]["subagent_id"] == sub_id and "Plan the trip" in note["message"]
        feed = await s.timeline.past(kinds=["notifications"])
        assert [i["ref"] for i in feed["items"] if i["title"] == "Told you: A helper was interrupted"] == [{"type": "chat", "id": sid}]

        now = await s.subagents.carry_on(sub_id)
        assert now["status"] == "running" and now["background"] and not now["can_resume"]
        with pytest.raises(CannotCarryOn):  # a second click
            await s.subagents.carry_on(sub_id)
        sub = await finished(s, sub_id)
        assert sub["status"] == "completed" and sub["summary"] == "The trip is planned." and not sub["can_resume"]
        assert used == ["jot one", "slow_change"]  # nothing ran twice

        [call] = llm.calls
        roles = [m["role"] for m in call["messages"]]
        assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "user"]
        assert "one" in call["messages"][3]["content"] and UNKNOWN_OUTCOME in call["messages"][5]["content"]
        assert call["messages"][-1]["content"] == RESUME_NOTE
        said = await s.store.recent_messages(sid, 5)
        assert "Background work finished" in said[-1]["content"] and "The trip is planned." in said[-1]["content"]
        row = await s.store.fetchone("SELECT messages, state FROM subagents WHERE id = ?", (sub_id,))
        assert row["messages"] is None and row["state"] is None  # nothing is kept once it is done
        with pytest.raises(CannotCarryOn):
            await s.subagents.carry_on(sub_id)
    finally:
        await s.stop()


async def test_a_look_up_that_was_cut_off_is_simply_made_again(config, isolated_home):
    _, sub_id, _, plugin = await cut_off(config, isolated_home, "look", slow="slow_look")
    llm = FakeProvider(replies=["Done."])
    s = await start(config, isolated_home, llm, "look")
    try:
        s.registry.register(plugin)
        await s.subagents.carry_on(sub_id)
        await finished(s, sub_id)
        sent = llm.calls[0]["messages"]
        assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "user"]
        assert UNKNOWN_OUTCOME not in json.dumps(sent)
    finally:
        await s.stop()


async def test_the_limits_of_the_turn_that_started_it_still_hold(config, isolated_home):
    _, sub_id, _, plugin = await cut_off(
        config, isolated_home, "limits", memory_allowed=False, untrusted="a web page", origin="proactive")
    seen: list[ToolContext] = []

    @tool("peek", risk=Risk.read)
    async def peek(ctx: ToolContext) -> str:
        """Look."""
        seen.append(ctx)
        return "ok"

    llm = FakeProvider(replies=[[tool_call("peek")], "Done."])
    s = await start(config, isolated_home, llm, "limits")
    try:
        s.registry.register(plugin)
        s.registry.register(make_plugin("peeking", peek))
        state = json.loads((await s.store.fetchone("SELECT state FROM subagents WHERE id = ?", (sub_id,)))["state"])
        state["tools"] = [*state["tools"], "peek", *MEMORY_TOOLS]  # even if the saved list named them
        await s.store.execute("UPDATE subagents SET state = ? WHERE id = ?", (json.dumps(state), sub_id))
        await s.subagents.carry_on(sub_id)
        await finished(s, sub_id)
        [ctx] = seen
        assert ctx.memory_allowed is False and ctx.untrusted == "a web page" and ctx.origin == "proactive"
        assert not {t["function"]["name"] for t in llm.calls[0]["tools"]} & set(MEMORY_TOOLS)
    finally:
        await s.stop()


async def test_steps_and_spending_count_from_the_start(config, isolated_home):
    config.subagents.max_rounds = 3
    _, sub_id, _, plugin = await cut_off(config, isolated_home, "rounds")  # two of the three used
    s = await start(config, isolated_home, FakeProvider(replies=[[tool_call("jot", text=str(n))] for n in range(5)]), "rounds")
    try:
        s.registry.register(plugin)
        await s.subagents.carry_on(sub_id)
        sub = await finished(s, sub_id)
        assert sub["status"] == "error" and "3 steps" in sub["error"] and sub["tool_calls"] == 3 and not sub["can_resume"]
    finally:
        await s.stop()


async def test_a_helper_cut_off_in_its_last_step_gets_no_extra_one(config, isolated_home):
    config.subagents.max_rounds = 2
    _, sub_id, _, plugin = await cut_off(config, isolated_home, "last")  # both used
    llm = FakeProvider(replies=["One more thing."])
    s = await start(config, isolated_home, llm, "last")
    try:
        s.registry.register(plugin)
        await s.subagents.carry_on(sub_id)
        sub = await finished(s, sub_id)
        assert sub["status"] == "error" and "2 steps" in sub["error"] and llm.calls == []
    finally:
        await s.stop()


async def test_tools_that_are_gone_are_not_replaced_by_others(config, isolated_home):
    _, sub_id, _, _ = await cut_off(config, isolated_home, "gone")
    llm = FakeProvider(replies=["Done."])
    s = await start(config, isolated_home, llm, "gone")  # its app isn't connected any more
    try:
        await s.subagents.carry_on(sub_id)
        assert (await finished(s, sub_id))["status"] == "completed"
        assert not llm.calls[0].get("tools")
    finally:
        await s.stop()


async def test_stopping_a_helper_that_is_just_being_picked_up_really_stops_it(config, isolated_home, monkeypatch):
    _, sub_id, _, plugin = await cut_off(config, isolated_home, "race")
    llm = FakeProvider(replies=["Done."])
    s = await start(config, isolated_home, llm, "race")
    try:
        s.registry.register(plugin)
        execute, stopping = s.store.execute, []

        async def slow(sql, *args):
            cur = await execute(sql, *args)
            if "SET status = 'running'" in sql:  # marked as working, its task not there yet
                stopping.append(asyncio.create_task(s.subagents.cancel(sub_id)))
                await asyncio.sleep(0.05)
            return cur

        monkeypatch.setattr(s.store, "execute", slow)
        await s.subagents.carry_on(sub_id)
        assert (await stopping[0])["status"] == "cancelled"
        assert not s.subagents.is_running(sub_id) and (await s.subagents.get(sub_id))["status"] == "cancelled"
        assert llm.calls == []
    finally:
        await s.stop()


async def test_stopping_a_run_stops_the_helper_it_was_just_picking_up(config, isolated_home, monkeypatch):
    _, one, _, plugin = await cut_off(config, isolated_home, "pair")
    s = await start(config, isolated_home, FakeProvider(replies=[[tool_call("slow_look")]] * 2), "pair")
    try:
        s.registry.register(plugin)
        await s.store.execute("UPDATE subagents SET background = 0, run_id = 'run', parent_call_id = 'call'")
        await s.store.execute(
            "INSERT INTO subagents(id, goal, kind, status, background, run_id, parent_call_id, started_at, state, messages)"
            " SELECT 'two', goal, kind, status, 0, run_id, parent_call_id, started_at, state, messages FROM subagents")
        execute, reached = s.store.execute, asyncio.Event()

        async def slow(sql, *args):
            cur = await execute(sql, *args)
            if "SET status = 'running'" in sql and "two" in args[0]:
                reached.set()
                await asyncio.sleep(5)
            return cur

        monkeypatch.setattr(s.store, "execute", slow)
        waiting = asyncio.create_task(s.subagents.finish_for_run("run"))
        await asyncio.wait_for(reached.wait(), 5)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        for sub_id in (one, "two"):
            assert (await s.subagents.get(sub_id))["status"] == "cancelled" and not s.subagents.is_running(sub_id)
    finally:
        await s.stop()


async def test_a_stopped_helper_an_incognito_chat_and_a_reader_have_nothing_to_carry_on(config, isolated_home):
    _, busy, plugin = desk()
    s = await start(config, isolated_home, FakeProvider(replies=[[tool_call("slow_look")]] * 2), "none")
    s.registry.register(plugin)
    out = await s.subagents.delegate("Wait", session_id=await s.store.create_session(channel="cli"), background=True,
                                     tools=["desk"])
    await asyncio.wait_for(busy.wait(), 5)
    stopped = await s.subagents.cancel(out["subagent_id"])
    assert stopped["status"] == "cancelled" and not stopped["can_resume"]
    busy.clear()
    secret = await s.store.create_session(channel="cli", incognito=True)
    hidden = await s.subagents.delegate("Private goal", session_id=secret, background=True, tools=["desk"])
    await asyncio.wait_for(busy.wait(), 5)
    row = dict(await s.store.fetchone("SELECT * FROM subagents WHERE id = ?", (hidden["subagent_id"],)))
    assert row["state"]
    await s.store.execute("INSERT INTO subagents(id, goal, kind, status, started_at) VALUES('r','Read it','reader','running','x')")
    # a crash: the incognito chat is still there when the engine starts again
    await s.subagents._offer_to_carry_on(row)
    assert not [n for n in await s.notifications.list() if "Private goal" in json.dumps(n)]
    await s.stop()
    s = await start(config, isolated_home, FakeProvider(), "none")
    try:
        assert await s.subagents.get(hidden["subagent_id"]) is None  # deleted with its chat (#154)
        reader = await s.subagents.get("r")
        assert reader["status"] == "error" and not reader["can_resume"]
        assert not [n for n in await s.notifications.list() if (n["payload"] or {}).get("event") == INTERRUPTED_EVENT]
    finally:
        await s.stop()


async def test_carry_on_route(config, isolated_home, monkeypatch):
    _, sub_id, _, _ = await cut_off(config, isolated_home, "route")
    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", "tok")
    s = SentientApp(config, llm=FakeProvider(replies=["Done."]), db_path=isolated_home / "route.db", enable_background=False)

    def call() -> None:
        with TestClient(create_app(s), headers={"Authorization": "Bearer tok"}) as c:
            assert c.get(f"/api/subagents/{sub_id}").json()["can_resume"] is True
            r = c.post(f"/api/subagents/{sub_id}/resume")
            assert r.status_code == 200 and r.json()["status"] == "running"
            assert c.post(f"/api/subagents/{sub_id}/resume").status_code == 409
            assert c.post("/api/subagents/nope/resume").status_code == 404

    await asyncio.to_thread(call)
