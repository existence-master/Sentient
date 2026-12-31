"""A paired device records a conversation (#171): ``/ws/capture`` to a meeting."""

from __future__ import annotations

import pytest
from starlette.websockets import WebSocketDisconnect

from sentient.meetings import service as meetings
from tests.meetings.test_meetings import hears, quiet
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


def capture(client, token: str):
    return client.websocket_connect(f"/ws/capture?node_token={token}")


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
    with capture(client, token) as ws:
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


def test_only_paired_devices_may_record(client):
    for query in ("", "?node_token=wrong", "?token=wrong"):
        with pytest.raises(WebSocketDisconnect) as refused, client.websocket_connect(f"/ws/capture{query}") as ws:
            ws.receive_json()
        assert refused.value.code == 4401
    assert client.core.meetings.recording is None
