"""REST routes for the browser package (owner: browser agent). Contract: docs/API.md section 12."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from sentient.browser.service import BrowserError
from sentient.gateway.deps import AUTH, get_core

router = APIRouter(tags=["browser"], dependencies=AUTH)


class OpenBody(BaseModel):
    url: str | None = None
    profile: str | None = None


class RecordingDone(BaseModel):
    about: str = ""


class ProfileBody(BaseModel):
    name: str
    kind: str = "launch"
    engine: str = ""
    endpoint: str = ""
    notes: str = ""


class ProfilePatch(BaseModel):
    name: str | None = None
    engine: str | None = None
    endpoint: str | None = None
    notes: str | None = None


@router.get("/api/browser/status")
async def browser_status(request: Request):
    return await get_core(request).browser.status()


@router.post("/api/browser/open")
async def browser_open(request: Request, body: OpenBody | None = None):
    """Show the browser in a visible window on the same profile so the user can sign in themselves."""
    try:
        return await get_core(request).browser.open_for_user(
            (body.url if body else None) or None, (body.profile if body else None) or None
        )
    except BrowserError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


class TakeOverBody(BaseModel):
    task_id: str = ""  # with run_id: the paused run this is for; it goes on when the browser is handed back
    run_id: str = ""


@router.post("/api/browser/take-over")
async def browser_take_over(request: Request, body: TakeOverBody | None = None):
    """The user gets the browser in a visible window; Sentient's browser steps wait until they hand it back (#191)."""
    core = get_core(request)
    run = page = None
    why = ""
    if body and body.run_id:
        page = await core.tasks.step_page(body.task_id, body.run_id)
        if page is None:
            raise HTTPException(status_code=409, detail="This task isn't waiting for you in the browser any more.")
        run, why = (body.task_id, body.run_id), page.pop("reason")
    try:
        return await core.browser.take_over(why=why, asked=run is not None, run=run, page=page)
    except BrowserError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


class HandBackBody(BaseModel):
    done: bool = True  # false: the user could not or did not want to do what Sentient asked for


@router.post("/api/browser/hand-back")
async def browser_hand_back(request: Request, body: HandBackBody | None = None):
    return await get_core(request).browser.hand_back(body.done if body else True)


@router.get("/api/browser/sign-ins")
async def browser_sign_ins(request: Request):
    """The sites the user signed in to in Sentient's browser (#111)."""
    return {"sign_ins": await get_core(request).browser.sign_ins()}


@router.delete("/api/browser/sign-ins")
async def browser_sign_out(request: Request, profile: str, site: str):
    """Sign out of a site: its cookies and stored data in that profile are deleted."""
    try:
        return {"sign_ins": await get_core(request).browser.sign_out(profile, site)}
    except BrowserError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/browser/recording")
async def recording_start(request: Request, body: OpenBody | None = None):
    """Show a window where the user does a task once while Sentient writes down the steps (#166)."""
    try:
        return await get_core(request).browser.start_recording(
            (body.url if body else None) or None, (body.profile if body else None) or None
        )
    except BrowserError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/browser/recording/save")
async def recording_save(request: Request, body: RecordingDone | None = None):
    """Turn what the user showed into a skill that waits for their review."""
    from sentient.skills.learn import LearnError

    core = get_core(request)
    try:
        recording = await core.browser.finish_recording()
    except BrowserError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        made = await core.evolution.skill_from_recording(recording, about=body.about if body else "")
    except BaseException as exc:
        await core.browser.recording_not_saved(recording)  # it can be saved again
        if isinstance(exc, LearnError):
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        raise
    await core.browser.discard_recording(recording)
    return made


@router.delete("/api/browser/recording")
async def recording_discard(request: Request):
    """Forget what was shown. Nothing of it was written to disk."""
    return await get_core(request).browser.discard_recording()


@router.get("/api/browser/profiles")
async def browser_profiles(request: Request):
    return get_core(request).browser.profiles()


@router.post("/api/browser/profiles")
async def browser_profile_create(request: Request, body: ProfileBody):
    try:
        return await get_core(request).browser.create_profile(
            body.name, body.kind, body.engine, body.endpoint, body.notes
        )
    except BrowserError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.patch("/api/browser/profiles/{name}")
async def browser_profile_update(request: Request, name: str, body: ProfilePatch):
    try:
        return await get_core(request).browser.update_profile(
            name, new_name=body.name, engine=body.engine, endpoint=body.endpoint, notes=body.notes
        )
    except BrowserError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/api/browser/profiles/{name}")
async def browser_profile_delete(request: Request, name: str):
    try:
        return await get_core(request).browser.delete_profile(name)
    except BrowserError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/browser/close")
async def browser_close(request: Request):
    return await get_core(request).browser.close()


@router.get("/api/browser/screenshot")
async def browser_screenshot(request: Request):
    image = await get_core(request).browser.capture_jpeg()
    if image is None:
        raise HTTPException(status_code=409, detail="The browser isn't open right now.")
    return Response(content=image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
