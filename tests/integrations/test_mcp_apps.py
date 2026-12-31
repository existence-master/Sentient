"""MCP Apps (#190): a server's own page for its results."""

import asyncio
import sys
from pathlib import Path

import pytest

from sentient.app import SentientApp
from tests.conftest import FakeProvider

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


async def test_a_page_and_what_it_may_call(app):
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
    # a rule that forbids the tool holds for the page too
    app.approvals.is_never = lambda tool: tool.name == "mcp_trains_next_trains"
    with pytest.raises(PermissionError, match="never"):
        await mcp.app_call("mcp_trains_next_trains", "next_trains", {"station": "Pune"})
