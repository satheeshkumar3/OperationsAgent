from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from app.models import UserRecord
from app.security.dependencies import require_scopes
from app.security.scopes import ADMIN

router = APIRouter(prefix="/api/v1/prompts", tags=["prompts"])


class PromptEntry(BaseModel):
    key: str
    content: str
    is_default: bool
    default: str


class PromptUpdateRequest(BaseModel):
    content: str


@router.get("", response_model=list[PromptEntry])
async def list_prompts(
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> list[PromptEntry]:
    """List all prompts — shows current value (DB override or default) for each key."""
    store = request.app.state.prompt_store
    entries = await store.list_all()
    return [PromptEntry(**e) for e in entries]


@router.get("/{key}", response_model=PromptEntry)
async def get_prompt(
    key: str,
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> PromptEntry:
    """Get a single prompt by key."""
    store = request.app.state.prompt_store
    all_entries = await store.list_all()
    for e in all_entries:
        if e["key"] == key:
            return PromptEntry(**e)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Prompt key {key!r} not found.")


@router.put("/{key}", response_model=PromptEntry)
async def update_prompt(
    key: str,
    body: PromptUpdateRequest,
    request: Request,
    user: UserRecord = Depends(require_scopes(ADMIN)),
) -> PromptEntry:
    """Override a prompt. Change takes effect on the next request — no restart needed."""
    store = request.app.state.prompt_store
    try:
        await store.update(key, body.content, updated_by=user.username)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    all_entries = await store.list_all()
    for e in all_entries:
        if e["key"] == key:
            return PromptEntry(**e)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Prompt key {key!r} not found.")


@router.delete("/{key}", status_code=status.HTTP_204_NO_CONTENT, response_model=None)
async def reset_prompt(
    key: str,
    request: Request,
    user: UserRecord = Depends(require_scopes(ADMIN)),
) -> None:
    """Reset a prompt to its hardcoded default (archives current version first)."""
    store = request.app.state.prompt_store
    await store.reset(key, updated_by=user.username)


class PromptHistoryEntry(BaseModel):
    version: int
    updated_by: str
    updated_at: str
    archived_at: str
    content_preview: str


class RollbackRequest(BaseModel):
    version: int


@router.get("/{key}/history", response_model=list[PromptHistoryEntry])
async def get_prompt_history(
    key: str,
    request: Request,
    limit: int = 20,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> list[PromptHistoryEntry]:
    """Return the version history for a prompt key (newest first)."""
    store = request.app.state.prompt_store
    entries = await store.get_history(key, limit=limit)
    if not entries:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No history found for prompt key {key!r}.",
        )
    return [PromptHistoryEntry(**e) for e in entries]


@router.post("/{key}/rollback", response_model=PromptEntry)
async def rollback_prompt(
    key: str,
    body: RollbackRequest,
    request: Request,
    user: UserRecord = Depends(require_scopes(ADMIN)),
) -> PromptEntry:
    """Rollback a prompt to a specific historical version.
    Use GET /{key}/history first to see available versions.
    """
    store = request.app.state.prompt_store
    try:
        await store.rollback(key, body.version, updated_by=user.username)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    all_entries = await store.list_all()
    for e in all_entries:
        if e["key"] == key:
            return PromptEntry(**e)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Prompt key {key!r} not found.")
