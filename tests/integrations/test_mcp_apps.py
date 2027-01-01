"""MCP Apps (#190): a server's own page for its results."""

import asyncio
import sys
from pathlib import Path

import pytest

from sentient import cards
from sentient.agent import rewind
from sentient.app import SentientApp
from tests.conftest import FakeProvider, tool_call

SERVER = Path(__file__).with_name("mcp_app_server.py")


@pytest.fixture
async def app(config, isolated_home, keychain):
    config.integrations.mcp_servers = {
        "Trains": {"transport": "stdio", "command": sys.executable, "args": [str(SERVER)], "enabled": True},
    }
    app = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "apps.db", enable_background=False)
    await app.start()
    try:
        for _ in range(300):
            if app.integrations.mcp.list()[0]["status"] == "connected":
                break
            await asyncio.sleep(0.2)
        yield app
    finally:
        await app.stop()


async def test_a_page_and_what_it_may_call(app, monkeypatch):
    async def ips(host):
        assert host == "api.trains.example"
        return ["93.184.215.14"]

    monkeypatch.setattr(cards, "_ips", ips)
    mcp = app.integrations.mcp
    server = mcp.list()[0]
    # what only the page uses is not offered to the model
    assert {t["name"]: t["app"] for t in server["tools"]} == {
        "mcp_trains_next_trains": True, "mcp_trains_book": True, "mcp_trains_model_only": True}
    ctx = app.agent.tool_context(None, "desktop")
    assert await app.registry.get("mcp_trains_next_trains").call(ctx, {"station": "Pune"}) == {"content": "Pune: 10:05"}

    page = await mcp.app_page("mcp_trains_next_trains")
    assert "Trains" in page["html"] and page["server"] == "Trains" and page["border"] is True
    assert page["connect"] == ["https://api.trains.example"] and page["resources"] == ["https://*.cdn.example"]

    one = await mcp.app_call("mcp_trains_next_trains", "one_train", {"number": 7})
    assert one["structuredContent"] == {"number": 7, "platform": 4} and one["content"][0]["type"] == "text"
    with pytest.raises(PermissionError, match="only look things up"):
        await mcp.app_call("mcp_trains_next_trains", "book", {"number": 7})
    for name in ("model_only", "nothing"):
        with pytest.raises(LookupError):
            await mcp.app_call("mcp_trains_next_trains", name, {})
    with pytest.raises(LookupError):
        await mcp.app_page("mcp_trains_one_train")
    # the page gets no further than the chat: a tool that is off, one that asks first and one that is never used
    one_train = mcp.servers["Trains"].app_tools["one_train"]
    app.registry._disabled.add(one_train.name)
    with pytest.raises(PermissionError, match="turned off"):
        await mcp.app_call("mcp_trains_next_trains", "one_train", {"number": 7})
    app.registry._disabled.discard(one_train.name)
    app.config.tools.approvals.mode = "always"
    with pytest.raises(PermissionError, match="asks you"):
        await mcp.app_call("mcp_trains_next_trains", "one_train", {"number": 7})
    app.config.tools.approvals.mode = "ask"
    assert "structuredContent" in await mcp.app_call("mcp_trains_next_trains", "one_train", {"number": 7})
    app.approvals.is_never = lambda tool: tool.name == "mcp_trains_next_trains"
    with pytest.raises(PermissionError, match="never"):
        await mcp.app_call("mcp_trains_next_trains", "next_trains", {"station": "Pune"})


async def test_the_page_gets_the_whole_answer(app):
    app.config.chat.tool_result_max_chars = 500
    sid = await app.store.create_session(channel="desktop")
    station = "Pune " * 400
    app.llm.replies = [[tool_call("mcp_trains_next_trains", station=station)], "At 10:05."]
    async for _ in app.agent.run_turn(sid, "Use mcp_trains_next_trains for Pune", channel="desktop"):
        pass
    row = await app.store.fetchone("SELECT * FROM messages WHERE role = 'tool' AND session_id = ?", (sid,))
    assert "Result cut" in row["content"]
    name, call = row["name"], row["tool_call_id"]
    whole = await app.store.app_result(name, call, sid)
    assert whole["content"][0]["text"] == f"{station}: 10:05"
    assert await app.store.app_result(name, call, "another chat") is None and await app.store.app_result("other", call) is None
    copy = await rewind.fork(app, sid)  # has its own: the original can go
    asked = await app.store.fetchone("SELECT id FROM messages WHERE role = 'user' AND session_id = ?", (sid,))
    await rewind.rewind(app, sid, asked["id"])
    assert await app.store.app_result(name, call, sid) is None
    await app.store.add_message(sid, "tool", "x", tool_call_id=call, name=name, app_result='{"content": []}')  # the same id again
    assert await app.store.app_result(name, call, sid) == {"content": []}
    await app.store.execute("DELETE FROM sessions WHERE id != ?", (copy,))
    assert await app.store.app_result(name, call, copy) == whole
    await app.store.execute("DELETE FROM sessions")
    assert await app.store.fetchall("SELECT * FROM app_results") == []


async def test_a_name_another_server_has_keeps_its_page_out(app):
    mcp = app.integrations.mcp
    conn = mcp.servers["Trains"]
    tools = (await conn.client.list_tools()).tools
    app.registry.unregister(conn.plugin.id)
    has = app.registry.has_tool
    app.registry.has_tool = lambda name: name == "mcp_trains_book" or has(name)
    mcp._register(conn, tools, {t.name for t in tools})
    assert "mcp_trains_next_trains" in conn.pages and "mcp_trains_book" not in conn.pages
