"""``WS /ws/capture``: a paired device records a conversation (#171, docs/NODES.md section 6.1).

The device sends its microphone as binary frames of raw 16 kHz mono PCM16; the conversation becomes a meeting like the
ones recorded on this computer. Unlike ``/ws/voice`` nothing talks back. A socket that drops doesn't end the
conversation: glasses lose Wi-Fi for a moment, and the same device may come back within ``SILENT_CLIENT_S`` seconds with
``&id=`` of the conversation. If that one has ended meanwhile, nothing is recorded.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect

from sentient.meetings.service import BYTES_PER_MS, SAMPLE_RATE, MeetingError
from sentient.voice.socket import UNAUTHORIZED, authorize_voice_socket

log = logging.getLogger(__name__)


async def capture_socket_endpoint(ws: WebSocket) -> None:
    """Complete endpoint: authorize (``?node_token=``, or the gateway token), then record. Needs ``app.state.sentient``."""
    core = getattr(ws.app.state, "sentient", None)
    if core is None:
        await ws.close(code=1011)
        return
    allowed, node = await authorize_voice_socket(ws, core)
    if not allowed:
        await ws.close(code=UNAUTHORIZED)
        return
    await serve_capture_socket(ws, core, node)


async def serve_capture_socket(ws: WebSocket, core: Any, node: dict[str, Any] | None) -> None:
    await ws.accept()

    async def send(obj: dict) -> None:
        with contextlib.suppress(Exception):  # the device is gone
            await ws.send_text(json.dumps(obj, ensure_ascii=False))

    async def refuse(exc: MeetingError) -> None:
        await send({"type": "error", "code": "not_recording" if exc.status == 409 else "bad_audio", "message": str(exc)})
        with contextlib.suppress(Exception):
            await ws.close()

    service = core.meetings
    try:
        rec = await service.capture(node, ws.query_params.get("id") or "")
    except MeetingError as exc:
        await refuse(exc)
        return
    await send({"type": "recording", "id": rec.id, "sample_rate": SAMPLE_RATE})

    async def tell_the_device() -> None:
        """Ended in Sentient (Stop, Turn off, Stop everything, too long): the device turns its microphone off."""
        await rec.ended.wait()
        await send({"type": "stopped", "id": rec.id})
        with contextlib.suppress(Exception):
            await ws.close()

    watcher = asyncio.create_task(tell_the_device(), name="meetings:capture")
    at: int | None = None
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            if (pcm := message.get("bytes")) is not None:
                now = int((time.monotonic() - rec.started) * 1000)
                length = len(pcm) // BYTES_PER_MS
                # frames follow each other; after a pause in the connection the clock on the wall counts
                if at is None or now - at > 5000:
                    at = max(at or 0, now - length)
                try:
                    await service.add_audio(rec.id, "you", at, pcm)
                except MeetingError as exc:
                    if service.recording is rec:
                        await refuse(exc)
                    else:  # it is ending in Sentient: the watcher tells the device
                        await rec.ended.wait()
                    return
                at += length
                continue
            with contextlib.suppress(ValueError, AttributeError):
                if json.loads(message.get("text") or "").get("type") == "stop":
                    # the watcher answers and closes; a device that hangs up meanwhile must not cut this short
                    ending = asyncio.create_task(service.end(rec.id), name="meetings:end")
                    await asyncio.shield(ending)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if rec.ended.is_set():
            with contextlib.suppress(Exception):
                await watcher
        else:
            watcher.cancel()
