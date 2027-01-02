"""One goal for several helpers and one answer (#109, docs/API.md section 10)."""

from __future__ import annotations

import asyncio

import pytest

from sentient.agent import coordinator
from sentient.agent.coordinator import parts_of
from sentient.app import SentientApp
from sentient.llm import claude_code
from sentient.llm.events import ToolResultEvent
from sentient.tools.base import ToolContext
from tests.conftest import FakeProvider, tool_call

PARTS = ["Find ways to get from Pune to Goa", "Find a place to stay in Goa"]


class Helpers(FakeProvider):
    """Every helper answers about its own goal, in whatever order they run. ``hold`` names a goal that waits."""

    def __init__(self, *args, hold: str = "", fail: str = "", silent: str = "", **kw):
        super().__init__(*args, **kw)
        self.hold, self.fail, self.silent, self.gate, self.seen = hold, fail, silent, asyncio.Event(), []
        self.together = self.most = 0

    async def stream(self, role, messages, tools=None, *, model=None):
        if "You are a subagent" not in str(messages[0]["content"]):
            async for chunk in super().stream(role, messages, tools, model=model):
                yield chunk
            return
        asked = messages[1]["content"]
        self.seen.append(asked)
        self.together += 1
        self.most = max(self.most, self.together)
        try:
            await asyncio.sleep(0.05)
            part = asked.splitlines()[0].removeprefix("Goal: ")
            if self.hold and self.hold in part:
                await self.gate.wait()
            if self.fail and self.fail in part:
                raise RuntimeError("the site is down")
            self.replies = [""] if self.silent and self.silent in part else [f"Report on: {part}"]
            async for chunk in super().stream(role, messages, tools, model=model):
                yield chunk
        finally:
            self.together -= 1


async def start(config, isolated_home, llm, name="co") -> SentientApp:
    return await SentientApp(config, llm=llm, db_path=isolated_home / f"{name}.db", enable_background=False).start()


async def until(check, seconds=8.0):
    for _ in range(int(seconds * 50)):
        if await check():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("waited in vain")


async def ended(app, sid):
    async def check():
        subs = await app.subagents.list_for_session(sid)
        return bool(subs) and all(s["status"] != "running" for s in subs)

    await until(check)
    return await app.subagents.list_for_session(sid)


def test_parts_however_the_model_wrote_them():
    assert parts_of({"parts": ["a  b", "a b", "", "c"]}) == ["a b", "c"]
    assert parts_of([{"goal": "a"}, {"title": "b"}, 3]) == ["a", "b", "3"]
    assert parts_of({"tasks": [str(n) for n in range(9)]}) == ["0", "1", "2", "3", "4"]
    assert parts_of({"parts": ["Find " + "a" * 394 + " plus sources"]}) == ["Find " + "a" * 394]  # cut at a space
    assert parts_of("nothing") == [] and parts_of({"parts": "one"}) == []


def test_what_a_small_model_says_about_tools_is_left_out():
    """From a real run on qwen3:8b."""
    assert parts_of({"parts": ["Delegate_task: Plan the travel.", "Plan the food."]}) == ["Plan the travel.", "Plan the food."]
    goal = "Split the trip planning into travel, stay, and food. Use delegate_task for each part to ensure budget adherence."
    assert coordinator.without_tool_names(goal) == "Split the trip planning into travel, stay, and food."
    assert coordinator.without_tool_names("Explain how delegate_task works") == "Explain how delegate_task works"


def test_adding_up_is_no_part():
    """It needs what the others find, so it would only guess."""
    parts = ["Find transport from Pune to Goa", "Find a place to stay", "Calculate the total estimated cost for the trip, including transport and stay"]
    assert parts_of({"parts": parts, "afterwards": "Write the plan"}) == parts[:2]
    for last in ("Calculate the total cost", "Add up the total costs of all the parts", "Estimate the total budget for the whole trip",
                 "Work out the total cost of these options"):
        assert parts_of({"parts": [*parts[:2], last]}) == parts[:2], last
    for last in ("Calculate the total cost of round-trip train tickets from Pune to Goa", "Estimate the total cost of hotels in Goa",
                 "Estimate the total cost of hotels in Goa, including taxes and fees"):  # one thing's price: nobody else finds it
        assert parts_of({"parts": [*parts[:2], last]}) == [*parts[:2], last], last
    for own in (["Calculate the total rainfall in Pune", "Find the driest month"],
                ["Find the driest month", "Find the hottest month", "Calculate the total rainfall in Pune"],
                ["Compare the total cost of ownership of both cars", "Find their range", "Find where to charge"]):
        assert parts_of({"parts": own}) == own


def test_reports_without_a_model_say_what_isnt_finished():
    text = coordinator.as_list([
        {"goal": "Trains", "status": "completed", "summary": "Two a day."},
        {"goal": "Hotels", "status": "error", "summary": "One so far.", "error": "the site is down"},
        {"goal": "Food", "status": "cancelled", "summary": None, "error": None},
    ])
    assert text == ("### Trains\n\nTwo a day.\n\n### Hotels\n\n**Not finished:** the site is down\n\nOne so far.\n\n"
                    "### Food\n\n**Not finished:** It was stopped.")


@pytest.mark.parametrize("channel", ["api", "mcp"])
async def test_another_app_gets_the_answer_itself_and_a_turn_without_memory_stays_private(config, isolated_home, monkeypatch, channel):
    """Nobody reads a later message in an app's chat."""
    config.openai_api.allow_memory = False
    llm = Helpers(json_replies=[{"parts": PARTS}])
    llm.text_replies = ["Take the train."]
    private = []
    for name in ("complete_json", "complete_text"):
        async def spy(role, *a, _real=getattr(llm, name), **kw):
            if role == "planner":
                private.append(claude_code.is_private())
            return await _real(role, *a, **kw)
        monkeypatch.setattr(llm, name, spy)
    app = await start(config, isolated_home, llm)
    try:
        sid = await app.store.create_session(channel=channel)
        ctx = ToolContext(app.store, app.config, llm, session_id=sid, channel=channel, memory_allowed=False, extra={"app": app})
        out = await app.registry.get("coordinate_goal").call(ctx, {"goal": "Plan a trip to Goa"})
        assert out["status"] == "completed" and out["summary"] == "Take the train."
        assert private == [True, True] and not claude_code.is_private()
    finally:
        await app.stop()


async def test_a_part_cant_be_made_into_a_task(config, isolated_home):
    app = await start(config, isolated_home, FakeProvider())
    try:
        ordinary = await app.subagents._tool_names("Plan the travel", "", ["tasks"], "executor")
        part = await app.subagents._tool_names("Plan the travel", "", ["tasks"], "executor", part=True)
    finally:
        await app.stop()
    assert "create_task_from_prompt" in ordinary and part == ["search_tasks", "get_task_status"]


async def test_one_request_several_helpers_one_answer(config, isolated_home):
    llm = Helpers([[tool_call("coordinate_goal", goal="Plan a trip to Goa", context="5 days in December")],
                   "Two things are being looked into."], json_replies=[{"parts": PARTS}])
    llm.text_replies = ["Trip title", "Take the train and stay in Calangute."]
    app = await start(config, isolated_home, llm)
    try:
        sid = await app.store.create_session(channel="desktop")
        events = [ev async for ev in app.agent.run_turn(sid, "plan a trip to Goa", channel="desktop")]
        result = next(e.result for e in events if isinstance(e, ToolResultEvent))
        assert result["status"] == "running" and result["parts"] == PARTS  # at once: the reply doesn't wait
        subs = await ended(app, sid)
        boss = next(s for s in subs if s["kind"] == "coordinator")
        helpers = [s for s in subs if s["kind"] == "worker"]
        assert boss["subagent_id"] == result["subagent_id"] and boss["background"] and boss["parent_call_id"] == "call_coordinate_goal"
        assert {s["goal"] for s in helpers} == set(PARTS) and {s["parent_call_id"] for s in helpers} == {boss["subagent_id"]}
        assert llm.most == 2  # at the same time
        train = next(a for a in llm.seen if PARTS[0] in a.splitlines()[0])
        assert "Plan a trip to Goa" in train and "5 days in December" in train and f"leave them out:\n- {PARTS[1]}" in train
        combined = next(c for c in llm.text_calls if c["role"] == "planner")["messages"][1]["content"]
        assert all(f"Report on: {p}" in combined for p in PARTS)

        async def messages():
            return [m["content"] for m in await app.store.recent_messages(sid, 50) if "Background work finished" in str(m["content"])]

        await until(messages)  # posted just after it has ended
        posted = await messages()
        assert len(posted) == 1 and posted[0].endswith(boss["summary"])  # one message, none from each helper
    finally:
        await app.stop()


async def test_a_part_that_fails_is_named_and_the_rest_still_counts(config, isolated_home):
    llm = Helpers(fail=PARTS[1], json_replies=[{"parts": PARTS}])
    llm.text_replies = [""]  # and the model that combines gives nothing either
    app = await start(config, isolated_home, llm)
    try:
        out = await app.subagents.coordinate("Plan a trip to Goa")
        assert out["status"] == "completed" and out["parts"] == PARTS
        assert f"Report on: {PARTS[0]}" in out["summary"] and f"### {PARTS[1]}" in out["summary"]
        asked = llm.text_calls[-1]["messages"][1]["content"]
        assert "THIS PART FAILED: " in asked and "the site is down" in asked
    finally:
        await app.stop()


async def test_a_part_that_comes_back_empty_is_not_finished(config, isolated_home):
    llm = Helpers(silent="stay", json_replies=[{"parts": PARTS}])
    llm.text_replies = ["Take the train."]
    app = await start(config, isolated_home, llm)
    try:
        answer = await app.subagents.coordinate("Plan a weekend in Goa")
        assert "**Not finished" in answer["summary"] and f"- {PARTS[1]}" in answer["summary"]
    finally:
        await app.stop()


async def test_one_piece_of_work_is_one_ordinary_helper(config, isolated_home):
    for answer in ({"parts": ["Find the time"]}, {"facts": []}):
        llm = Helpers(json_replies=[answer])
        app = await start(config, isolated_home, llm, f"one{len(answer)}{'facts' in answer}")
        try:
            out = await app.subagents.coordinate("Find out what time it is")
            row = await app.subagents.get(out["subagent_id"])
            assert row["kind"] == "worker" and out["summary"] == "Report on: Find out what time it is" and "parts" not in out
        finally:
            await app.stop()
    config.subagents.enabled = False
    app = await start(config, isolated_home, Helpers(), "off")
    try:
        assert "turned off" in (await app.subagents.coordinate("Plan a trip"))["error"]
    finally:
        await app.stop()


async def test_a_part_that_only_saved_files_found_something():
    results = [{"goal": "Make the sheet", "status": "completed", "summary": "", "files": ["plan.xlsx", "map.png"]},
               {"goal": "Look", "status": "completed", "summary": ""}]
    assert "Saved files: plan.xlsx, map.png" in coordinator.as_list(results) and "No result." in coordinator.as_list(results)
    llm = FakeProvider()
    llm.text_replies = ["Done."]
    await coordinator.combine(llm, "Plan it", "", results)
    asked = llm.text_calls[0]["messages"][1]["content"]
    assert "## Report 1: Make the sheet\nSaved files: plan.xlsx, map.png" in asked and asked.count("(nothing found)") == 1


async def test_stopping_before_a_helper_has_started_leaves_none_running(config, isolated_home, monkeypatch):
    app = await start(config, isolated_home, Helpers(json_replies=[{"parts": PARTS}]))
    try:
        sid, real, saved, never = await app.store.create_session(channel="desktop"), app.subagents.get, set(), asyncio.Event()

        async def get(sub_id, *, events=True):
            sub = await real(sub_id, events=events)
            if sub and sub["kind"] == "worker" and sub_id not in saved:  # its row is there, its task is not
                saved.add(sub_id)
                await never.wait()
            return sub

        async def both_saved():
            return len(saved) == 2

        monkeypatch.setattr(app.subagents, "get", get)
        boss = await app.subagents.coordinate("Plan a trip to Goa", session_id=sid, background=True)
        await until(both_saved)
        await app.subagents.cancel(boss["subagent_id"])
        assert [s["status"] for s in await app.subagents.list_for_session(sid)] == ["cancelled"] * 3
    finally:
        await app.stop()


async def test_stopping_one_helper_and_stopping_all(config, isolated_home):
    llm = Helpers(hold=PARTS[1], json_replies=[{"parts": PARTS}, {"parts": PARTS}])
    llm.text_replies = ["Take the train."]
    app = await start(config, isolated_home, llm)
    try:
        sid = await app.store.create_session(channel="desktop")

        async def held():
            subs = await app.subagents.list_for_session(sid)
            working = [s["goal"] for s in subs if s["status"] == "running" and s["kind"] == "worker"]
            return working == [PARTS[1]] and llm.together == 1

        await app.subagents.coordinate("Plan a trip to Goa", session_id=sid, background=True)
        await until(held)
        one = next(s for s in await app.subagents.list_for_session(sid) if s["goal"] == PARTS[1])
        await app.subagents.cancel(one["subagent_id"])
        boss = next(s for s in await ended(app, sid) if s["kind"] == "coordinator")
        assert boss["status"] == "completed" and boss["summary"] == (
            f"Take the train.\n\n**Not finished, so not in this answer or only in part:**\n- {PARTS[1]}")
        assert "THIS PART FAILED: it was stopped" in llm.text_calls[-1]["messages"][1]["content"]

        async def posted():
            return any("Background work finished" in str(m["content"]) for m in await app.store.recent_messages(sid, 50))

        await until(posted)  # it comes just after the work has ended
        before = len(await app.store.recent_messages(sid, 50))
        second = await app.subagents.coordinate("Plan it again", session_id=sid, background=True)
        await until(held)
        await app.store.execute("UPDATE subagents SET tool_calls = 7, files_created = ? WHERE parent_call_id = ? AND goal = ?",
                                ('["report.txt"]', second["subagent_id"], PARTS[0]))
        await app.subagents.cancel(second["subagent_id"])
        subs = await ended(app, sid)
        boss = next(s for s in subs if s["subagent_id"] == second["subagent_id"])
        assert boss["tool_calls"] == 7 and boss["files_created"] == ["report.txt"]  # what was done before it was stopped
        again = [s for s in subs if s["subagent_id"] == second["subagent_id"] or s["parent_call_id"] == second["subagent_id"]]
        assert sorted(s["status"] for s in again) == ["cancelled", "cancelled", "completed"]
        assert len(await app.store.recent_messages(sid, 50)) == before  # nothing is said about work the user stopped
    finally:
        await app.stop()


async def test_a_restart_keeps_what_was_done(config, isolated_home):
    llm = Helpers(hold=PARTS[1], json_replies=[{"parts": PARTS}])
    app = await start(config, isolated_home, llm)
    sid = await app.store.create_session(channel="desktop")
    out = await app.subagents.coordinate("Plan a trip to Goa", session_id=sid, background=True)

    async def first_done():
        return [s for s in await app.subagents.list_for_session(sid) if s["status"] == "completed"] and len(llm.seen) == 2

    await until(first_done)
    await app.stop()

    llm = Helpers()
    llm.text_replies = ["Take the train."]
    app = await start(config, isolated_home, llm)
    try:
        subs = await app.subagents.list_for_session(sid)
        assert [s["kind"] for s in subs if s["can_resume"]] == ["coordinator"]  # one thing to carry on, not each helper
        offers = [n for n in await app.store.fetchall("SELECT payload FROM notifications") if "interrupted" in str(n["payload"])]
        assert len(offers) == 1
        await app.subagents.carry_on(out["subagent_id"])
        subs = await ended(app, sid)
        assert {s["status"] for s in subs} == {"completed"} and len(subs) == 3
        assert len(llm.seen) == 1 and PARTS[1] in llm.seen[0].splitlines()[0]  # the finished part isn't done again
        assert f"Report on: {PARTS[0]}" in llm.text_calls[-1]["messages"][1]["content"]
        # a part cut off half-way couldn't say what it had read; once all have ended, nothing outside was (#666)
        marks = await app.store.fetchall("SELECT untrusted FROM subagents")
        assert [m["untrusted"] for m in marks] == ["", "", ""] and await app.agent.chat_mark(sid) == ""
    finally:
        await app.stop()


async def test_a_task_waits_for_the_answer_and_helpers_cant_coordinate(config, isolated_home):
    llm = Helpers(json_replies=[{"parts": PARTS}])
    llm.text_replies = ["Take the train."]
    app = await start(config, isolated_home, llm)
    try:
        sid = await app.store.create_session(channel="desktop")
        ctx = app.agent.tool_context(sid, "task")
        ctx.extra["run_id"] = "run"
        tool = app.registry.get("coordinate_goal")
        out = await tool.call(ctx, {"goal": "Plan a trip to Goa"})
        assert out["status"] == "completed" and out["summary"] == "Take the train."
        ctx.extra["subagent_id"] = "x"
        assert "cannot start other" in (await tool.call(ctx, {"goal": "Plan a trip"}))["error"]
        assert app.subagents.policy(sid)(tool, tool.risk, {})
    finally:
        await app.stop()


def test_long_reports_are_cut_to_what_fits():
    results = [{"goal": p, "status": "completed", "summary": "x" * 50_000} for p in PARTS]
    llm = FakeProvider()
    llm.text_replies = ["ok"]
    assert asyncio.run(coordinator.combine(llm, "g", "", results)) == "ok"
    assert len(llm.text_calls[0]["messages"][1]["content"]) < coordinator.MAX_REPORT_CHARS + 500
