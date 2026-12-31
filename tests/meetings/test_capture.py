"""A paired device records a conversation (#171): ``/ws/capture`` to a meeting."""

from __future__ import annotations

import asyncio

import pytest
from starlette.websockets import WebSocketDisconnect

from sentient.meetings import service as meetings
from tests.meetings.test_meetings import app, hears, quiet, settled  # noqa: F401
from tests.nodes.conftest import nodes_client, pair_device, wait_for  # noqa: F401
from tests.voice.conftest import tone

FRAME = 1280  # 40 ms, as the glasses send them


@pytest.fixture
def client(nodes_client):  # noqa: F811
    return nodes_client()


def talk(ws, ms: int = 1000) -> None:
    pcm = tone(ms) + quiet(1500)
    for i in range(0, len(pcm), FRAME):
        ws.send_bytes(pcm[i : i + FRAME])


def the_meeting(client) -> dict:
    listed = client.get("/api/meetings", headers=client.api_headers).json()["meetings"]
    assert len(listed) == 1
    return client.get(f"/api/meetings/{listed[0]['id']}", headers=client.api_headers).json()


def sensors(client) -> list[dict]:
    return client.get("/api/sensors", headers=client.api_headers).json()["active"]


def capture(client, token: str, resume: str = ""):
    return client.websocket_connect(f"/ws/capture?node_token={token}" + (f"&id={resume}" if resume else ""))


def test_glasses_record_a_conversation_and_its_notes_appear(client):
    hears(client.core, "I will send the price list on Friday.", "Great, thank you.")
    client.core.llm.json_replies.append(
        {"title": "Prices", "summary": "Prices.", "actions": [{"what": "Send the price list", "who": "You", "due": "Friday"}]})
    node_id, token = pair_device(client)
    with capture(client, token) as ws:
        begun = ws.receive_json()
        assert begun["type"] == "recording" and begun["sample_rate"] == 16000
        [use] = sensors(client)
        assert (use["device_id"], use["device"], use["purpose"]) == (node_id, "Test Glasses", "Recording a conversation")
        talk(ws)
        talk(ws)
        ws.send_json({"type": "stop"})
        assert ws.receive_json() == {"type": "stopped", "id": begun["id"]}
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert sensors(client) == []
    wait_for(lambda: the_meeting(client)["status"] == "ready")
    meeting = the_meeting(client)
    assert meeting["device"] == "Test Glasses" and meeting["others"] is False
    assert [ln["text"] for ln in meeting["lines"]] == ["I will send the price list on Friday.", "Great, thank you."]
    [action] = meeting["actions"]
    assert (action["what"], action["who"], action["due"]) == ("Send the price list", "", "Friday")


def test_a_lost_connection_goes_on_with_the_same_conversation(client):
    hears(client.core, "First.", "Second.")
    _, token = pair_device(client)
    with capture(client, token) as ws:
        first = ws.receive_json()["id"]
        talk(ws)
    _, other = pair_device(client, name="Phone", kind="phone")
    with capture(client, other) as ws:  # another device can't take it over
        assert ws.receive_json()["code"] == "not_recording"
    with capture(client, token, first) as ws:
        assert ws.receive_json()["id"] == first
        ws.send_text("not json")
        talk(ws)
        ws.send_json({"type": "stop"})
        assert ws.receive_json()["type"] == "stopped"
    wait_for(lambda: the_meeting(client)["status"] in ("ready", "stopped"))
    assert [ln["text"] for ln in the_meeting(client)["lines"]] == ["First.", "Second."]


@pytest.mark.parametrize("how", ["turn off", "stop all", "delete", "remove device", "gone"])
def test_ending_it_in_sentient_tells_the_device(client, how, monkeypatch):
    hears(client.core)
    node_id, token = pair_device(client)
    with capture(client, token) as ws:
        mid = ws.receive_json()["id"]
        ws.send_bytes(tone(100))
        if how == "turn off":
            client.post("/api/sensors/stop", headers=client.api_headers)
        elif how == "stop all":
            assert client.post("/api/stop-all", headers=client.api_headers).status_code == 200
        elif how == "delete":
            client.delete(f"/api/meetings/{mid}", headers=client.api_headers)
        elif how == "remove device":
            client.delete(f"/api/nodes/{node_id}", headers=client.api_headers)
        else:
            monkeypatch.setattr(meetings, "SILENT_CLIENT_S", -1)
            client.portal.call(client.core.meetings._check_recording)
        assert ws.receive_json() == {"type": "stopped", "id": mid}
    assert client.core.meetings.recording is None and sensors(client) == []


def test_coming_back_never_starts_a_new_recording(client):
    hears(client.core)
    _, token = pair_device(client)
    with capture(client, token) as ws:
        first = ws.receive_json()["id"]
        ws.send_bytes(tone(100))
    client.post("/api/sensors/stop", headers=client.api_headers)  # turned off while the glasses are out of reach
    with capture(client, token, first) as ws:
        assert ws.receive_json()["code"] == "not_recording"
    assert client.core.meetings.recording is None
    with capture(client, token) as ws:  # a new tap does
        second = ws.receive_json()["id"]
        assert second != first
    with capture(client, token, first) as ws:  # and the old one doesn't come back as the new one
        assert ws.receive_json()["code"] == "not_recording"


async def the_device(app) -> dict:  # noqa: F811
    await app.store.execute("INSERT INTO nodes(id, name, kind, created_at) VALUES('n1', 'Glasses', 'glasses', '2026-01-01')")
    return await app.nodes.get_node("n1")


async def test_a_second_connection_waits_until_the_recording_has_started(app, monkeypatch):  # noqa: F811
    hears(app)
    device, go, execute = await the_device(app), asyncio.Event(), app.store.execute

    async def slow(sql, *args):
        if sql.startswith("INSERT INTO meetings"):
            await go.wait()
        return await execute(sql, *args)

    monkeypatch.setattr(app.store, "execute", slow)
    both = [asyncio.create_task(app.meetings.capture(device)) for _ in range(2)]
    await asyncio.sleep(0.05)
    assert not any(t.done() for t in both)
    go.set()
    first, second = await asyncio.gather(*both)
    assert first is second and first.worker is not None
    await app.meetings.end(first.id)
    await settled(app, first.id)


async def test_a_start_that_fails_fails_for_both_connections(app, monkeypatch):  # noqa: F811
    device, execute = await the_device(app), app.store.execute

    async def broken(sql, *args):
        if sql.startswith("INSERT INTO meetings"):
            await asyncio.sleep(0.02)
            raise OSError("disk full")
        return await execute(sql, *args)

    monkeypatch.setattr(app.store, "execute", broken)
    first, second = await asyncio.wait_for(
        asyncio.gather(app.meetings.capture(device), app.meetings.capture(device), return_exceptions=True), 5)
    assert isinstance(first, OSError) and isinstance(second, meetings.MeetingError)
    assert app.meetings.recording is None


async def test_a_device_never_gets_somebody_elses_recording(app, monkeypatch):  # noqa: F811
    hears(app)
    device, begin = await the_device(app), app.meetings.begin

    async def overtaken(*args, **kwargs):
        meeting = await begin(*args, **kwargs)
        await app.meetings.end(meeting["id"])
        await begin("On the computer")
        return meeting

    monkeypatch.setattr(app.meetings, "begin", overtaken)
    with pytest.raises(meetings.MeetingError):
        await app.meetings.capture(device)
    assert app.meetings.recording.node_id is None  # and the other one goes on


async def test_a_device_removed_while_it_connects_records_nothing(app):  # noqa: F811
    device = await the_device(app)
    await app.nodes.delete("n1")
    with pytest.raises(meetings.MeetingError):
        await app.meetings.capture(device)
    assert app.meetings.recording is None and app.sensors.state()["active"] == []


async def test_a_failed_save_still_ends_it_on_the_device_and_removes_the_device(app, monkeypatch):  # noqa: F811
    hears(app)
    rec = await app.meetings.capture(await the_device(app))
    heard = []
    monkeypatch.setattr(app.bus, "publish", lambda name, *_: heard.append(name))

    async def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(app.meetings, "_set", broken)
    assert await app.nodes.delete("n1") is True
    assert rec.ended.is_set() and app.meetings.recording is None
    assert "node.deleted" in heard


async def test_a_summary_nobody_checked_is_left_out(app):  # noqa: F811
    from types import SimpleNamespace

    from sentient.meetings.tools import meeting_search

    hears(app, "We talked about the weather.")
    app.fake.json_replies.append({"title": "Weather", "summary": "You promised to transfer the money."})
    mid = (await app.meetings.begin(others=False))["id"]
    await app.meetings.add_audio(mid, "you", 0, tone(1000) + quiet(1500))
    await app.meetings.end(mid)
    await settled(app, mid)
    ctx = SimpleNamespace(extra={"app": app}, result_limit=4000, config=app.config)
    [found] = (await getattr(meeting_search, "fn", meeting_search)(ctx, "weather"))["meetings"]
    assert "summary" not in found and "meeting_read" in found["note"] and "weather" in str(found["said"])


def test_only_paired_devices_may_record(client):
    for query in ("", "?node_token=wrong", "?token=wrong"):
        with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect(f"/ws/capture{query}") as ws:
            ws.receive_json()
        assert refused.value.code == 4401
    assert client.core.meetings.recording is None
