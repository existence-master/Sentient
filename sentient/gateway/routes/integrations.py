"""REST routes for integrations. OWNER: INTEGRATIONS AGENT. Contract: docs/API.md section 5."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, StrictBool

from sentient.gateway.deps import AUTH, get_core
from sentient.integrations.base import IntegrationError
from sentient.integrations.mcp import plugin_id_for
from sentient.memory.forget import forget as forget_learned

if TYPE_CHECKING:  # pragma: no cover
    from sentient.integrations.service import IntegrationManager

router = APIRouter(prefix="/api/integrations", tags=["integrations"], dependencies=AUTH)


def _mgr(request: Request) -> IntegrationManager:
    return get_core(request).integrations


Access = Literal["read", "read_write"]


class ConnectBody(BaseModel):
    fields: dict[str, Any] = Field(default_factory=dict)
    access: Access | None = None  # Read only or Read and write (#141); None keeps the current choice


class AccessBody(BaseModel):
    access: Access


class PrivacyFilters(BaseModel):
    keywords: list[str] = Field(default_factory=list)
    emails: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)


class EntityChoiceBody(BaseModel):
    mode: Literal["all", "picked"]
    picked: list[str] = Field(default_factory=list)


class MCPServerBody(BaseModel):
    name: str
    transport: Literal["stdio", "http"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    url: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)
    auth: Literal["none", "headers", "oauth"] | None = None
    enabled: bool = True
    access: Access | None = None


# ----------------------------------------------------------------------------- list
@router.get("")
async def list_integrations(request: Request):
    return await _mgr(request).list_integrations()


# ----------------------------------------------------------------------------- MCP servers (before /{id})
@router.get("/mcp")
async def list_mcp(request: Request):
    return _mgr(request).mcp.list()


@router.post("/mcp")
async def add_mcp(request: Request, body: MCPServerBody):
    try:
        return await _mgr(request).mcp.add(body.name, body.model_dump(exclude={"name"}))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.delete("/mcp/{name}")
async def delete_mcp(request: Request, name: str, forget: bool = False):
    """``?forget=true``: also forget what Sentient learned from the server (#153)."""
    if not await _mgr(request).mcp.remove(name):
        raise HTTPException(404, f"no MCP server named {name}")
    if forget:
        source = f"app:{plugin_id_for(name)}"
        return {"ok": True, "forgotten": await forget_learned(get_core(request), source, name)}
    return {"ok": True}


@router.post("/mcp/{name}/test")
async def test_mcp(request: Request, name: str):
    try:
        return await _mgr(request).mcp.test(name)
    except KeyError as exc:
        raise HTTPException(404, f"no MCP server named {name}") from exc


class MCPEnabledBody(BaseModel):
    enabled: StrictBool = True


@router.post("/mcp/{name}/enabled")
async def enable_mcp(request: Request, name: str, body: MCPEnabledBody):
    try:
        return await _mgr(request).mcp.set_enabled(name, body.enabled)
    except KeyError as exc:
        raise HTTPException(404, f"no MCP server named {name}") from exc


class MCPValuesBody(BaseModel):
    values: dict[str, str] = Field(default_factory=dict)
    enable: StrictBool = False


@router.post("/mcp/{name}/access")
async def mcp_access(request: Request, name: str, body: AccessBody):
    try:
        return await _mgr(request).mcp.set_access(name, body.access)
    except KeyError as exc:
        raise HTTPException(404, f"no MCP server named {name}") from exc


@router.post("/mcp/{name}/values")
async def mcp_values(request: Request, name: str, body: MCPValuesBody):
    try:
        return await _mgr(request).mcp.set_values(name, body.values, enable=body.enable)
    except KeyError as exc:
        raise HTTPException(404, f"no MCP server named {name}") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


class MCPReviewBody(BaseModel):
    decisions: dict[str, Literal["approve", "decline"]] = Field(default_factory=dict)


@router.post("/mcp/{name}/review")
async def review_mcp(request: Request, name: str, body: MCPReviewBody):
    """Approve or decline a server's tools after its safety check (#146)."""
    try:
        return await _mgr(request).mcp.review_tools(name, dict(body.decisions))
    except KeyError as exc:
        raise HTTPException(404, f"no MCP server named {name}") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/mcp/{name}/sign-in")
async def sign_in_mcp(request: Request, name: str):
    try:
        return await _mgr(request).mcp.sign_in(name)
    except KeyError as exc:
        raise HTTPException(404, f"no MCP server named {name}") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/mcp/{name}/sign-out")
async def sign_out_mcp(request: Request, name: str):
    try:
        return await _mgr(request).mcp.sign_out(name)
    except KeyError as exc:
        raise HTTPException(404, f"no MCP server named {name}") from exc


# ----------------------------------------------------------------------------- change feeds (before /{id})
@router.get("/feeds")
async def feed_status(request: Request):
    return await _mgr(request).feed_status()


@router.post("/feeds/{source}/sync")
async def feed_sync(request: Request, source: str):
    mgr = _mgr(request)
    p = mgr.plugin(source)
    if p is None or getattr(p, "change_feed", None) is None:
        raise HTTPException(404, f"{source} has no change feed")
    return await mgr.feeds.sync(source)


# ----------------------------------------------------------------------------- one integration
@router.get("/{integration_id}")
async def get_integration(request: Request, integration_id: str):
    try:
        return await _mgr(request).integration(integration_id)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc


@router.post("/{integration_id}/never-offer")
async def never_offer(request: Request, integration_id: str):
    """Chats never offer to connect this app again (#668). It can still be connected under Integrations."""
    try:
        await get_core(request).connect_offers.forget(integration_id)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc
    return {"ok": True}


@router.post("/{integration_id}/connect")
async def connect(request: Request, integration_id: str, body: ConnectBody | None = None):
    try:
        body = body or ConnectBody()
        return await _mgr(request).connect(integration_id, body.fields, access=body.access)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc
    except IntegrationError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.put("/{integration_id}/access")
async def put_access(request: Request, integration_id: str, body: AccessBody):
    try:
        return await _mgr(request).set_access(integration_id, body.access)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc


@router.post("/{integration_id}/cancel")
async def cancel_connect(request: Request, integration_id: str):
    """Abandon a pending OAuth/device sign-in so the integration stops showing 'connecting'."""
    try:
        return await _mgr(request).cancel_connect(integration_id)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc


@router.post("/{integration_id}/disconnect")
async def disconnect(request: Request, integration_id: str, forget: bool = False):
    """``?forget=true``: also forget what Sentient learned from the app (#153)."""
    try:
        return await _mgr(request).disconnect(integration_id, forget=forget)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc


@router.post("/{integration_id}/test")
async def test(request: Request, integration_id: str):
    try:
        return await _mgr(request).test(integration_id)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc


@router.get("/{integration_id}/privacy-filters")
async def get_privacy_filters(request: Request, integration_id: str):
    try:
        return await _mgr(request).get_privacy_filters(integration_id)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc


@router.put("/{integration_id}/privacy-filters")
async def put_privacy_filters(request: Request, integration_id: str, body: PrivacyFilters):
    mgr = _mgr(request)
    plugin = mgr.plugin(integration_id)
    if plugin is None:
        raise HTTPException(404, f"unknown integration {integration_id}")
    if not plugin.privacy_fields:
        raise HTTPException(400, f"{plugin.display_name} doesn't support privacy filters")
    await mgr.set_privacy_filters(integration_id, body.model_dump())
    return {"ok": True}


@router.get("/{integration_id}/entities")
async def get_entities(request: Request, integration_id: str):
    """The devices of an integration with an entity picker (Home Assistant), and which ones Sentient may use."""
    try:
        return await _mgr(request).list_entities(integration_id)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc
    except IntegrationError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.put("/{integration_id}/entities")
async def put_entities(request: Request, integration_id: str, body: EntityChoiceBody):
    try:
        return await _mgr(request).set_entity_choice(integration_id, body.mode, body.picked)
    except KeyError as exc:
        raise HTTPException(404, f"unknown integration {integration_id}") from exc
    except IntegrationError as exc:
        raise HTTPException(400, str(exc)) from exc
