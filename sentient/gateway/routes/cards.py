"""Cards and MCP App widgets in the chat (owner: core, #190). Contract: docs/API.md section 26."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from sentient import cards
from sentient.gateway.deps import AUTH, get_core

router = APIRouter(tags=["cards"])


class ReportBody(BaseModel):
    session_id: str | None = None
    errors: list[str] = Field(default_factory=list, max_length=50)


class AppCallBody(BaseModel):
    name: str
    arguments: dict = Field(default_factory=dict)


@router.get("/cards/frame")
async def card_frame(connect: Annotated[list[str], Query()] = [], resources: Annotated[list[str], Query()] = []):  # noqa: B006
    """The empty page a card runs in. Without a token on purpose: it holds nothing and may do nothing."""
    return HTMLResponse(cards.FRAME, headers=cards.frame_headers(connect, resources))


@router.post("/api/cards/{call_id}/report", dependencies=AUTH)
async def card_report(request: Request, call_id: str, body: ReportBody):
    core = get_core(request)
    await core.cards.report(core.store, body.session_id, call_id, body.errors)
    return {"ok": True}


@router.get("/api/mcp-apps/{tool_name}", dependencies=AUTH)
async def mcp_app(request: Request, tool_name: str):
    """The widget of an MCP tool: ``{html, connect, resources, border}``."""
    try:
        return await get_core(request).integrations.mcp.app_page(tool_name)
    except LookupError as exc:
        raise HTTPException(404, str(exc.args[0])) from exc


@router.get("/api/mcp-apps/{tool_name}/result", dependencies=AUTH)
async def mcp_app_result(request: Request, tool_name: str, call_id: str, session_id: str | None = None):
    """What the server answered to one call, whole, for its own page."""
    result = await get_core(request).store.app_result(tool_name, call_id, session_id)
    if result is None:
        raise HTTPException(404, "The whole result wasn't kept.")
    return result


@router.post("/api/mcp-apps/{tool_name}/call", dependencies=AUTH)
async def mcp_app_call(request: Request, tool_name: str, body: AppCallBody):
    """A widget asks for a tool of its own server."""
    try:
        return await get_core(request).integrations.mcp.app_call(tool_name, body.name, body.arguments)
    except LookupError as exc:
        raise HTTPException(404, str(exc.args[0])) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
