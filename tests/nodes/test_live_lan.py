"""Real servers: the gateway plus the TLS LAN listener in a thread, and the reference node over wss."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import ssl
import threading
import time
import wave
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from sentient.app import SentientApp
from sentient.gateway.app import create_app
from sentient.nodes.reference import ReferenceNode
from tests.conftest import FakeProvider

TOKEN = "live-gateway-token"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _insecure_ssl() -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


@pytest.fixture
def live(config, isolated_home, monkeypatch):
    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", TOKEN)
    gw_port, lan_port = _free_port(), _free_port()
    config.nodes.lan_enabled = True
    config.nodes.lan_port = lan_port
    config.nodes.mdns_enabled = False
    core = SentientApp(config, llm=FakeProvider(), db_path=isolated_home / "live.db", enable_background=False)
    core.nodes.lan_host = "127.0.0.1"
    server = uvicorn.Server(uvicorn.Config(create_app(core), host="127.0.0.1", port=gw_port, log_level="warning"))
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=lambda: loop.run_until_complete(server.serve()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not (server.started and core.nodes.lan and core.nodes.lan.running):
        time.sleep(0.05)
    assert server.started and core.nodes.lan and core.nodes.lan.running, core.nodes.lan_status()
    yield SimpleNamespace(
        core=core, loop=loop, gw=f"http://127.0.0.1:{gw_port}", lan=f"127.0.0.1:{lan_port}",
        auth={"Authorization": f"Bearer {TOKEN}"},
    )
    server.should_exit = True
    thread.join(20)


async def test_reference_node_over_lan_tls(live, tmp_path):
    async with httpx.AsyncClient(timeout=20) as http:
        status = (await http.get(f"{live.gw}/api/nodes/lan", headers=live.auth)).json()
        assert status["running"] and len(status["fingerprint"]) == 64
        pairing = (await http.post(f"{live.gw}/api/nodes/pairing", headers=live.auth)).json()
        assert pairing["fingerprint"] == status["fingerprint"]

        lines: list[str] = []
        node = ReferenceNode(
            f"wss://{live.lan}/ws/node", code=pairing["code"], name="Live Glasses", fingerprint=status["fingerprint"],
            speech=False, directory=tmp_path, out=lines.append, interactive=False,
        )
        task = asyncio.create_task(node.run())
        try:
            await asyncio.wait_for(node.welcomed.wait(), 20)
            res = await http.post(
                f"{live.gw}/api/nodes/{node.node_id}/invoke",
                json={"capability": "display.text", "params": {"text": "Hello from the engine"}},
                headers=live.auth,
            )
            assert res.json() == {"ok": True, "data": {"shown": True}}
            assert any("Hello from the engine" in line for line in lines)
            nodes = (await http.get(f"{live.gw}/api/nodes", headers=live.auth)).json()
            assert nodes[0]["connection"] == "lan" and nodes[0]["online"]
        finally:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task

        saved = json.loads(node.file.read_text())
        assert saved["token"] and saved["fingerprint"] == status["fingerprint"]

        # the LAN listener never exposes the main API, but serves the web app
        lan_http = httpx.AsyncClient(verify=False, timeout=10)
        async with lan_http:
            assert (await lan_http.get(f"https://{live.lan}/api/nodes", headers=live.auth)).status_code == 404
            assert (await lan_http.get(f"https://{live.lan}/api/health")).status_code == 404
            web = await lan_http.get(f"https://{live.lan}/node/")
            assert web.status_code == 200 and "Pair" in web.text

        # the gateway token does not authenticate on the LAN
        async with connect(f"wss://{live.lan}/ws/node?token={TOKEN}", ssl=_insecure_ssl()) as ws:
            await ws.send(json.dumps({"type": "hello", "name": "x", "capabilities": []}))
            err = json.loads(await ws.recv())
            assert err["code"] == "pairing_required"

        # voice on the LAN accepts the node token and nothing else
        async with connect(f"wss://{live.lan}/ws/voice?node_token={saved['token']}", ssl=_insecure_ssl()) as ws:
            await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
            assert json.loads(await ws.recv())["type"] == "ready"
            await ws.send(json.dumps({"type": "stop"}))
        with pytest.raises(InvalidStatus):
            async with connect(f"wss://{live.lan}/ws/voice?token={TOKEN}", ssl=_insecure_ssl()):
                pass

        # a wrong pinned fingerprint stops the node before it sends anything
        bad = ReferenceNode(
            f"wss://{live.lan}/ws/node", name="Live Glasses", fingerprint="00" * 32, speech=False,
            directory=tmp_path, out=lines.append, interactive=False,
        )
        assert await asyncio.wait_for(bad.run(), 20) == 1
        assert any("does not match" in line for line in lines)


async def test_recording_sends_the_token_only_to_the_pinned_certificate(tmp_path):
    """The token is in the address, so another computer that answers must not even see the request (#171)."""
    from sentient.nodes.reference import NodeFatal
    from sentient.nodes.tls import ensure_certificate

    ours, theirs = ensure_certificate(tmp_path / "a", ips=["127.0.0.1"]), ensure_certificate(tmp_path / "b", ips=["127.0.0.1"])
    seen: list[bytes] = []

    async def listen(reader, writer):
        with contextlib.suppress(OSError):
            seen.append(await reader.read(100))
        writer.close()

    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(theirs.cert_file, theirs.key_file)
    server = await asyncio.start_server(listen, "127.0.0.1", 0, ssl=server_ctx)
    port = server.sockets[0].getsockname()[1]
    wav = tmp_path / "talk.wav"
    with wave.open(str(wav), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(b"\0" * 3200)

    def node(fingerprint: str) -> ReferenceNode:
        n = ReferenceNode(f"wss://127.0.0.1:{port}/ws/node", fingerprint=fingerprint, speech=False,
                          directory=tmp_path, out=lambda _: None, interactive=False)
        n.saved["token"] = "secret-token"
        return n

    try:
        with pytest.raises(NodeFatal):
            await node(ours.fingerprint).record(str(wav))
        # it answered the check with the right certificate and the connection with another one
        pinned = await node(theirs.fingerprint).pinned_context()
        server_ctx.load_cert_chain(ours.cert_file, ours.key_file)
        with pytest.raises(ssl.SSLCertVerificationError):
            await connect(f"wss://127.0.0.1:{port}/ws/capture?node_token=secret-token", ssl=pinned)
        await asyncio.sleep(0.1)
        assert b"".join(seen) == b""
    finally:
        server.close()


async def test_reference_node_records_over_tls_and_can_be_called_off(live, tmp_path):
    lines: list[str] = []
    async with httpx.AsyncClient(timeout=20) as http:
        pairing = (await http.post(f"{live.gw}/api/nodes/pairing", headers=live.auth)).json()
    node = ReferenceNode(f"wss://{live.lan}/ws/node", code=pairing["code"], name="Glasses", speech=False,
                         fingerprint=pairing["fingerprint"], directory=tmp_path, out=lines.append, interactive=False)
    task = asyncio.create_task(node.run())
    await asyncio.wait_for(node.welcomed.wait(), 20)
    wav = tmp_path / "talk.wav"
    with wave.open(str(wav), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(b"\0" * 32000 * 20)
    try:
        assert await asyncio.wait_for(node.record(str(wav), speed=100), 30)
        # called off as soon as Sentient has begun, before its answer was read
        start = asyncio.create_task(node.record(str(wav)))
        for _ in range(500):
            if live.core.meetings.recording is not None:
                break
            await asyncio.sleep(0.01)
        start.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await start
        for _ in range(200):
            if live.core.meetings.recording is None:
                break
            await asyncio.sleep(0.01)
        assert live.core.meetings.recording is None
    finally:
        task.cancel()
        with contextlib.suppress(BaseException):
            await task


def test_lan_listener_follows_config(live):
    live.core.config.nodes.lan_enabled = False
    live.loop.call_soon_threadsafe(live.core.bus.publish, "config.updated", {"sections": ["nodes"]})
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and live.core.nodes.lan is not None:
        time.sleep(0.05)
    assert live.core.nodes.lan is None
    assert httpx.get(f"{live.gw}/api/nodes/lan", headers=live.auth).json()["running"] is False
