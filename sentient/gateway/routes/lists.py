"""REST routes for the user's lists (owner: lists, #690). Contract: docs/API.md section 27."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from sentient.gateway.deps import AUTH, get_core
from sentient.lists.service import ListError

router = APIRouter(prefix="/api/lists", tags=["lists"], dependencies=AUTH)


class NameBody(BaseModel):
    name: str


class ItemsBody(BaseModel):
    items: list[str]


class ItemBody(BaseModel):
    text: str | None = None
    done: bool | None = None


class IdsBody(BaseModel):
    ids: list[str]


def _or_404(found: Any, what: str = "list") -> Any:
    if not found:
        raise HTTPException(404, f"That {what} is gone.")
    return found


@router.get("")
async def all_lists(request: Request):
    return {"lists": await get_core(request).lists.all()}


@router.post("")
async def create_list(request: Request, body: NameBody):
    try:
        return await get_core(request).lists.create(body.name)
    except ListError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/{list_id}")
async def get_list(request: Request, list_id: str):
    return _or_404(await get_core(request).lists.get(list_id))


@router.patch("/{list_id}")
async def rename_list(request: Request, list_id: str, body: NameBody):
    try:
        return _or_404(await get_core(request).lists.rename(list_id, body.name))
    except ListError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.delete("/{list_id}")
async def delete_list(request: Request, list_id: str):
    _or_404(await get_core(request).lists.delete(list_id))
    return {"ok": True}


@router.post("/{list_id}/restore")
async def restore_list(request: Request, list_id: str):
    try:
        return _or_404(await get_core(request).lists.restore(list_id))
    except ListError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/{list_id}/items")
async def add_items(request: Request, list_id: str, body: ItemsBody):
    lists = get_core(request).lists
    _or_404(await lists.get(list_id))
    try:
        done = await lists.add_to(list_id, body.items)
    except ListError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**done, "already": [i["text"] for i in done["already"]]}


@router.patch("/{list_id}/items/{item_id}")
async def change_item(request: Request, list_id: str, item_id: str, body: ItemBody):
    try:
        return _or_404(await get_core(request).lists.change_item(list_id, item_id, text=body.text, done=body.done), "item")
    except ListError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.delete("/{list_id}/items/{item_id}")
async def delete_item(request: Request, list_id: str, item_id: str):
    done = _or_404(await get_core(request).lists.delete_items(list_id, [item_id]))
    _or_404(done["deleted"], "item")
    return done


@router.post("/{list_id}/clear-done")
async def clear_done(request: Request, list_id: str):
    """Delete everything that is ticked off."""
    return _or_404(await get_core(request).lists.delete_items(list_id, done=True))


@router.post("/{list_id}/items/restore")
async def restore_items(request: Request, list_id: str, body: IdsBody):
    try:
        return _or_404(await get_core(request).lists.restore_items(list_id, body.ids))
    except ListError as exc:
        raise HTTPException(409, str(exc)) from exc
