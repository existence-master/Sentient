"""Cards in the chat (#190): the frame, and errors that reach the model."""

import asyncio
import json

import httpx
import pytest

from sentient import cards
from sentient.app import SentientApp
from sentient.gateway.app import create_app
from tests.conftest import FakeProvider, tool_call


@pytest.fixture
async def app(config, isolated_home):
    config.tools.approvals.mode = "off"
    app = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "cards.db", enable_background=False)
    await app.start()
    yield app
    await app.stop()


def test_what_a_frame_may_do():
    policy = cards.frame_headers([], [])["Content-Security-Policy"]
    assert "sandbox allow-scripts allow-forms;" in policy and "form-action 'none'" in policy and "default-src 'none'" in policy and "connect-src 'none'" in policy
    assert "http" not in policy and "allow-same-origin" not in policy
    assert cards.frame_headers([], [])["Connection-Allowlist"] == "()"  # the only thing that stops WebRTC
    headers = cards.frame_headers(["wss://live.example", "https://x.example/path", "http://y.example"], ["https://cdn.example:8443", "wss://z.example"])
    assert headers["Connection-Allowlist"] == '("https://live.example/*" "https://cdn.example:8443/*")'  # it never matches wss
    policy = headers["Content-Security-Policy"]
    assert "connect-src wss://live.example;" in policy and "script-src 'unsafe-inline' https://cdn.example:8443;" in policy
    assert "x.example" not in policy and "y.example" not in policy and "z.example" not in policy
    bad = ["*", "https://*", "https://localhost", "https://127.0.0.1", "https://[::1]", "https://a.example 'unsafe-eval'", "https://pc.lan:80", 3, None]
    assert cards.domains(bad) == [] and cards.domains("https://a.example") == [] and cards.domains(None) == []


async def stored(app):
    """The newest stored result of a card."""
    row = await app.store.fetchone("SELECT content FROM messages WHERE role = 'tool' ORDER BY rowid DESC LIMIT 1")
    return json.loads(row["content"])


async def show(app, report):
    """One turn with a card; ``report(call_id)`` stands in for the window."""
    sid = await app.store.create_session(channel="desktop")
    app.llm.replies = [[tool_call("show_card", title="Tip", html="<p>5</p>")], "Here it is."]
    async for event in app.agent.run_turn(sid, "Show me a tip calculator card", channel="desktop"):
        if event.type == "tool_call":
            app.window = asyncio.create_task(report(event.call_id))
    return "call_show_card", await stored(app)


async def test_errors_go_back_to_the_model(app, monkeypatch):
    async def window(errors):
        async def report(call):
            await asyncio.sleep(0.05)
            await app.cards.report(app.store, None, call, errors)
        return report

    monkeypatch.setattr(cards, "LATE_S", 0)
    call, result = await show(app, await window([]))
    assert result == {"shown": True}
    # a button that fails later is read with the next message
    await app.cards.report(app.store, None, call, ["x is not defined\n (line 3)"] * 9)
    await app.cards.report(app.store, None, "another-call", ["not this one"])
    assert (await stored(app))["errors_when_used"] == ["x is not defined (line 3)"] * 3

    _, result = await show(app, await window(["Chart is not defined"]))
    assert "Chart is not defined" in result["error"] and "doesn't see it" in result["error"]

    async def nobody(call):
        return None

    monkeypatch.setattr("sentient.cards.CardReports.wait.__defaults__", (0.05,))
    _, result = await show(app, nobody)
    assert result == {"shown": True, "note": cards.NOT_LOOKED_AT}


async def test_two_chats_can_use_the_same_call_id(app):
    a, b = (asyncio.create_task(app.cards.wait(s, "call_0")) for s in ("a", "b"))
    await asyncio.sleep(0)
    await app.cards.report(app.store, "b", "call_0", ["broken"])
    await app.cards.report(app.store, "a", "call_0", [])
    assert await a == [] and await b == ["broken"]
    ids = [await app.store.create_session(channel="desktop") for _ in range(2)]
    for sid in ids:
        await app.store.add_message(sid, "tool", '{"shown": true}', tool_call_id="call_0", name="show_card")
    await app.cards.report(app.store, ids[0], "call_0", ["late"])
    first, second = [(await app.store.recent_messages(sid, 1))[0]["content"] for sid in ids]
    assert "late" in first and second == '{"shown": true}'
    # the keyword index follows, so the chat is found by the new words and can still be deleted
    found = await app.store.fetchall("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'late'")
    assert len(found) == 1
    await app.store.execute("INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')")


async def test_an_error_before_the_result_is_stored_is_kept(app):
    sid = await app.store.create_session(channel="desktop")
    late = asyncio.create_task(app.cards.report(app.store, sid, "c9", ["too early"]))
    await asyncio.sleep(0.05)  # another call of the same step is still running
    assert not late.done()
    await app.store.add_message(sid, "tool", '{"shown": true}', tool_call_id="c9", name="show_card")
    await asyncio.wait_for(late, 5)
    assert (await stored(app))["errors_when_used"] == ["too early"]


async def test_an_error_after_the_result_is_there_for_the_next_message(app, monkeypatch):
    monkeypatch.setattr(cards, "EARLY_S", 60)
    sid = await app.store.create_session(channel="desktop")
    await app.store.add_message(sid, "tool", '{"shown": true}', tool_call_id="c9", name="show_card")
    await asyncio.wait_for(app.cards.report(app.store, sid, "c9", ["button broke"]), 5)
    assert (await stored(app))["errors_when_used"] == ["button broke"]


async def test_a_name_that_leads_home_is_left_out(monkeypatch):
    leads = {"api.example.com": ["93.184.215.14"], "router.example.com": ["93.184.215.14", "192.168.1.1"],
             "me.example.com": ["::1"], "vpn.example.com": ["100.64.0.5"], "gone.example.com": []}

    async def ips(host):
        return leads[host]

    monkeypatch.setattr(cards, "_ips", ips)
    assert await cards.on_the_web([f"https://{h}" for h in leads] + ["https://*.example.com", "https://nas.local"]) == [
        "https://api.example.com", "https://*.example.com"]


async def test_a_report_can_come_before_its_call_waits(app):
    for errors in ([], ["broken"]):  # the user said yes: the window runs the card at once
        early = asyncio.create_task(app.cards.report(app.store, "s", "c1", errors))
        await asyncio.sleep(0.05)
        assert await app.cards.wait("other", "c1", 0.05) is None
        assert await app.cards.wait("s", "c1", 0.05) == errors
        await asyncio.wait_for(early, 5)
        assert app.cards._early == [] and await app.cards.wait("s", "c1", 0.05) is None


async def test_reports_at_the_same_time_keep_the_search_whole(app):
    sid = await app.store.create_session(channel="desktop")
    await app.store.add_message(sid, "tool", '{"shown": true}', tool_call_id="c", name="show_card")
    await asyncio.gather(*(app.cards.report(app.store, sid, "c", [f"word{i}"]) for i in range(8)))
    await app.store.execute("INSERT INTO messages_fts(messages_fts, rank) VALUES('integrity-check', 1)")
    kept = (await stored(app))["errors_when_used"][0]
    for i in range(8):
        found = await app.store.fetchall("SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?", (f"word{i}",))
        assert len(found) == (kept == f"word{i}")
    await app.store.execute("DELETE FROM sessions WHERE id = ?", (sid,))
    await app.store.execute("INSERT INTO messages_fts(messages_fts, rank) VALUES('integrity-check', 1)")


async def test_only_in_the_window(app):
    tool = app.registry.get("show_card")
    for ctx in (app.agent.tool_context("s", "telegram"), app.agent.tool_context(None, "desktop")):
        assert "error" in await tool.call(ctx, {"title": "x", "html": "<p>x</p>"})


async def test_a_diagram_is_written_instead(app, monkeypatch):
    monkeypatch.setattr("sentient.cards.CardReports.wait.__defaults__", (0.01,))
    tool = app.registry.get("show_card")
    ctx = app.agent.tool_context("s", "desktop")
    monkeypatch.setattr("sentient.tools.base.current_call", lambda: ("c1", None))
    for title, html in (("Making_Tea_Flowchart", "<svg></svg>"), ("Tea", "<pre class='mermaid'>graph TD</pre>")):
        assert "```mermaid" in (await tool.call(ctx, {"title": title, "html": html}))["error"]
    for title, html in (("Bar chart", "<svg></svg>"), ("Venn diagram to play with", "<input type=range><svg></svg>")):
        assert (await tool.call(ctx, {"title": title, "html": html}))["shown"]


async def test_the_routes(app, monkeypatch):
    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", "t")
    api = create_app(app)
    api.state.sentient, api.state.token = app, "t"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        frame = await client.get("/cards/frame", params={"connect": "https://api.example", "resources": "https://cdn.example"})
        assert frame.status_code == 200 and "https://api.example" in frame.headers["content-security-policy"]
        assert (await client.post("/api/cards/c1/report", json={"errors": []})).status_code == 401
        client.headers["Authorization"] = "Bearer t"
        monkeypatch.setattr(cards, "LATE_S", 0)
        assert (await client.post("/api/cards/c1/report", json={"errors": ["x"]})).json() == {"ok": True}
        assert (await client.get("/api/mcp-apps/mcp_x_y/result", params={"call_id": "c1"})).status_code == 404
        assert (await client.get("/api/mcp-apps/mcp_x_y")).status_code == 404
        assert (await client.post("/api/mcp-apps/mcp_x_y/call", json={"name": "y"})).status_code == 404
