from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sentient import paths
from sentient.app import SentientApp
from sentient.integrations import mcp as mcp_module
from sentient.integrations.mcp import _ServerErrLog, mcp_tool_name
from tests.conftest import FakeProvider

SERVER = Path(__file__).with_name("mcp_echo_server.py")
LEAKY_SERVER = Path(__file__).with_name("mcp_leaky_server.py")


def test_tool_name_sanitizing():
    assert mcp_tool_name("My Server!", "Get-Weather.now") == "mcp_my_server_get_weather_now"
    long = mcp_tool_name("s" * 40, "t" * 40)
    assert len(long) == 64 and long.startswith("mcp_sss")
    assert long != mcp_tool_name("s" * 40, "t" * 41)


async def _wait_status(app, name: str, status: str, timeout: float = 60) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        server = next(s for s in app.integrations.mcp.list() if s["name"] == name)
        if server["status"] == status:
            return server
        await asyncio.sleep(0.2)
    raise AssertionError(f"{name} never reached {status}: {server}")


async def test_mcp_stdio_server_lifecycle(config, isolated_home, keychain):
    gate = isolated_home / "echo-may-start"
    config.integrations.mcp_servers = {
        "Echo Test": {"transport": "stdio", "command": sys.executable, "args": [str(SERVER), "--wait-for", str(gate)],
                      "enabled": True},
    }
    app = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "mcp.db", enable_background=False)
    # the server can't answer until the gate opens, so start-up only returns if it doesn't wait for MCP servers
    await asyncio.wait_for(app.start(), 120)
    try:
        waiting = next(s for s in app.integrations.mcp.list() if s["name"] == "Echo Test")
        assert waiting["status"] in {"disconnected", "connecting"}
        gate.touch()
        server = await _wait_status(app, "Echo Test", "connected")
        risks = {t["name"]: t["risk"] for t in server["tools"]}
        assert risks == {"mcp_echo_test_echo": "read", "mcp_echo_test_add_numbers": "write",
                         "mcp_echo_test_explode": "write"}
        assert "mcp_echo_test" in await app.integrations.connected_plugins()
        assert await app.integrations.is_connected("mcp_echo_test")

        ctx = app.agent.tool_context(None, "test")
        add = app.registry.get("mcp_echo_test_add_numbers")
        params = add.openai_schema()["function"]["parameters"]
        assert set(params["properties"]) == {"a", "b"} and params["required"] == ["a", "b"]
        assert await add.call(ctx, {"a": 2, "b": 3}) == {"content": "5"}  # no repeated structured copy (#264)
        assert add.shorten_fn is None  # only known long results (Composio search) get a shortener (#264)
        assert await app.registry.get("mcp_echo_test_echo").call(ctx, {"text": "hi"}) == {"content": "echo: hi"}
        assert "error" in await app.registry.get("mcp_echo_test_explode").call(ctx, {})

        tested = await app.integrations.mcp.test("Echo Test")
        assert tested["ok"] is True and "echo" in tested["tools"]

        assert await app.integrations.mcp.remove("Echo Test")
        assert app.registry.get("mcp_echo_test_add_numbers") is None
        assert "Echo Test" not in app.config.integrations.mcp_servers
    finally:
        await app.stop()


async def test_mcp_add_with_env_secret_and_broken_server(app, keychain):
    added = await app.integrations.mcp.add(
        "echo2", {"transport": "stdio", "command": sys.executable, "args": [str(SERVER)], "env": {"ECHO_TOKEN": "s3cret"}},
        wait_s=60)
    assert added["status"] == "connected" and added["env_keys"] == ["ECHO_TOKEN"]
    assert "s3cret" in keychain["mcp:echo2"]
    assert app.config.integrations.mcp_servers["echo2"]["env_keys"] == ["ECHO_TOKEN"]
    assert "s3cret" not in paths.config_file().read_text(encoding="utf-8")

    broken = await app.integrations.mcp.add(
        "broken", {"transport": "stdio", "command": "definitely-not-a-real-command-xyz", "args": []}, wait_s=30)
    assert broken["status"] == "error" and broken["error"]
    assert (await app.integrations.mcp.test("broken"))["ok"] is False
    await app.integrations.mcp.remove("broken")
    await app.integrations.mcp.remove("echo2")
    assert "mcp:echo2" not in keychain


async def test_mcp_server_stderr_is_logged_without_its_key(app, keychain, caplog):
    """#614: what a stdio server prints goes through the key filter before it reaches the log."""
    token = "sk-leaky-test-1234567890"
    # a saved value can span lines and end in a newline (a pasted key); each line must be hidden
    token = token + "\nsk-leaky-second-line-0123456789\n"
    with caplog.at_level(logging.INFO, logger="sentient.integrations.mcp"):
        added = await app.integrations.mcp.add(
            "leaky", {"transport": "stdio", "command": sys.executable, "args": [str(LEAKY_SERVER)],
                      "env": {"LEAKY_TOKEN": token}},
            wait_s=60)
        assert added["status"] == "connected"
        # the reader thread logs asynchronously; keep INFO on until both records have drained
        for _ in range(100):
            if "starting with key" in caplog.text and "[truncated]" in caplog.text:
                break
            await asyncio.sleep(0.1)
    for line in token.splitlines():
        assert line not in caplog.text
    assert "mcp server leaky: starting with key <secret>" in caplog.text
    assert caplog.text.count("<secret>") >= 2  # the second line of the value is hidden too
    assert "x" * 5000 not in caplog.text and "[truncated]" in caplog.text  # very long lines are cut
    await app.integrations.mcp.remove("leaky")


def test_a_key_cut_by_the_read_limit_leaves_nothing(caplog):
    """#614: a line with many four-byte characters reaches the read limit before the character limit."""
    key = "sk-" + "k3y" * 42
    with caplog.at_level(logging.INFO, logger="sentient.integrations.mcp"):
        errlog = _ServerErrLog("leaky", {"KEY": key}).start()
        errlog.stream.write("\U0001f600" * 1990 + key + " more\nnext line\n")
        errlog.close()
    assert "[truncated]" in caplog.text and "next line" in caplog.text
    assert "sk-" not in caplog.text


@pytest.mark.parametrize(("values", "line", "kept"), [
    # a short value is how a longer one starts: hiding the short one first would leave the longer one's middle
    (["token-short", "token-short-and-a-much-longer-tail"], "key token-short-and-a-mu", "key "),
    # the last letters of a whole value are also how another one starts
    (["first-secret-ab", "ab-second-secret"], "key first-secret-ab", "key "),
    (["first-secret-ab", "ab-second-secret"], "key first-secret-ab-sec", "key "),
    # one reaches into the next, which reaches into the one that was cut
    (["first-long-secret-XY", "XY-middle-key-ZZ", "ZZ-tail-secret"], "key first-long-secret-XY-middle-key-ZZ-ta", "key "),
    (["first-long-secret-XY"], "key first-long-secret-XY and fir", "key <secret> and "),
])
def test_overlapping_keys_leave_nothing_at_the_cut(caplog, values, line, kept):
    caplog.set_level(logging.INFO, logger="sentient.integrations.mcp")
    log = _ServerErrLog("s", {str(n): v for n, v in enumerate(values)})
    log._emit(line, truncated=True)
    log.stream.close()
    os.close(log._read_fd)
    assert caplog.messages == [f"mcp server s: {kept}… [truncated]"]


@pytest.mark.parametrize(("line", "kept"), [
    ("key first-long-secret-XY-middle-key-ZZ-tail-secret end", "key <secret> end"),
    ("ZZ-tail-secret, XY-middle-key-ZZ", "<secret>, <secret>"),
    ("nothing here", "nothing here"),
])
def test_overlapping_keys_inside_a_line(caplog, line, kept):
    caplog.set_level(logging.INFO, logger="sentient.integrations.mcp")
    log = _ServerErrLog("s", {"a": "first-long-secret-XY", "b": "XY-middle-key-ZZ", "c": "ZZ-tail-secret"})
    log._emit(line)
    log.stream.close()
    os.close(log._read_fd)
    assert caplog.messages == [f"mcp server s: {kept}"]


def test_a_process_the_server_left_running_does_not_keep_the_reader(caplog):
    """#614: it inherited stderr, so the pipe itself stays open until that process ends."""
    with caplog.at_level(logging.INFO, logger="sentient.integrations.mcp"):
        errlog = _ServerErrLog("parent", {}).start()
        left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stderr=errlog.stream)
        try:
            errlog.stream.write("last words without a newline")
            began = time.monotonic()
            errlog.close()
            assert not errlog._thread.is_alive() and time.monotonic() - began < 1.5
            assert left.poll() is None
        finally:
            left.kill()
            left.wait()
    assert [r.getMessage() for r in caplog.records] == ["mcp server parent: last words without a newline"]


def test_server_errlog_clips_to_the_connection_budget(caplog, monkeypatch):
    """#614: the last logged line is clipped so one connection never passes the total cap."""
    monkeypatch.setattr(mcp_module, "MAX_SERVER_LOG_TOTAL", 2500)
    errlog = _ServerErrLog("chatty", {"KEY": "  padded-secret-value \n"})
    assert errlog._redact("key is padded-secret-value ok") == "key is <secret> ok"
    with caplog.at_level(logging.INFO, logger="sentient.integrations.mcp"):
        errlog._emit("a" * 2000)
        errlog._emit("b" * 2000)  # only 500 characters of budget are left
        errlog._emit("c" * 2000)  # budget spent: drained, not logged
    assert errlog._written == 2500
    assert "b" * 500 in caplog.text and "b" * 501 not in caplog.text
    assert "c" * 100 not in caplog.text and "limit reached" in caplog.text
    errlog.stream.close()  # never started; just release the pipe
    os.close(errlog._read_fd)
