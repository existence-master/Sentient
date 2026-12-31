"""REST routes for meeting notes (owner: meetings, #160). Contract: docs/API.md section 25."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from sentient.gateway.deps import AUTH, get_core
from sentient.llm.locality import runs_here
from sentient.meetings import MeetingError
from sentient.meetings.service import MAX_CHUNK_BYTES
from sentient.meetings.socket import capture_socket_endpoint

router = APIRouter(prefix="/api/meetings", tags=["meetings"], dependencies=AUTH)
device_router = APIRouter()  # the socket checks its own token


class BeginBody(BaseModel):
    title: str = ""
    others: bool = True  # false: only the microphone is recorded


class PatchBody(BaseModel):
    title: str


def _refused(exc: MeetingError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


def _found(meeting: dict | None) -> dict:
    if meeting is None:
        raise HTTPException(404, "no such meeting")
    return meeting


@router.get("")
async def list_meetings(request: Request):
    core = get_core(request)
    svc = core.meetings
    model = core.llm.model_for("primary")
    return {
        "meetings": await svc.overview(), "recording": svc.recording.id if svc.recording else None,
        "notes_model": {"model": model, "here": runs_here(core.config, model)},
    }


@router.post("", status_code=201)
async def begin_meeting(request: Request, body: BeginBody):
    try:
        return await get_core(request).meetings.begin(body.title, others=body.others)
    except MeetingError as exc:
        raise _refused(exc) from exc


@router.get("/{meeting_id}")
async def get_meeting(request: Request, meeting_id: str):
    return _found(await get_core(request).meetings.get(meeting_id))


@router.patch("/{meeting_id}")
async def rename_meeting(request: Request, meeting_id: str, body: PatchBody):
    return _found(await get_core(request).meetings.rename(meeting_id, body.title))


@router.delete("/{meeting_id}")
async def remove_meeting(request: Request, meeting_id: str):
    if not await get_core(request).meetings.remove(meeting_id):
        raise HTTPException(404, "no such meeting")
    return {"removed": True}


@router.post("/{meeting_id}/audio")
async def add_audio(request: Request, meeting_id: str, track: str, at_ms: int):
    """The body is raw 16 kHz mono PCM16. 409 once the meeting is no longer recorded: the client stops too."""
    if int(request.headers.get("content-length") or 0) > MAX_CHUNK_BYTES:
        raise HTTPException(413, "That is too much audio at once.")
    try:
        await get_core(request).meetings.add_audio(meeting_id, track, at_ms, await request.body())
    except MeetingError as exc:
        raise _refused(exc) from exc
    return {"recording": True}


@router.post("/{meeting_id}/stop")
async def stop_meeting(request: Request, meeting_id: str):
    svc = get_core(request).meetings
    await svc.end(meeting_id)
    return _found(await svc.get(meeting_id))


@router.post("/{meeting_id}/notes", status_code=202)
async def write_notes(request: Request, meeting_id: str):
    """Write the notes again from the transcript."""
    try:
        return _found(await get_core(request).meetings.write_again(meeting_id))
    except MeetingError as exc:
        raise _refused(exc) from exc


@router.post("/{meeting_id}/actions/{index}/task", status_code=201)
async def make_task(request: Request, meeting_id: str, index: int):
    try:
        return await get_core(request).meetings.make_task(meeting_id, index)
    except MeetingError as exc:
        raise _refused(exc) from exc


device_router.add_api_websocket_route("/ws/capture", capture_socket_endpoint)
