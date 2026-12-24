from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

from app.api.deps import container
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.media import ConversationOut, RenameRequest
from app.utils.errors import NotFoundError
from app.utils.security import get_owner

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request, owner: str = Depends(get_owner)) -> ChatResponse:
    return await container(request).chat.chat(
        owner, body.message, body.conversation_id, body.attachment_ids, body.speak,
        reasoning_mode=body.reasoning_mode, use_memory=body.use_memory, topic=body.topic,
    )


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request, owner: str = Depends(get_owner)):
    """Server-Sent Events: start, step (workflow progress), token (live text), final, error."""
    agen = container(request).chat.stream(
        owner, body.message, body.conversation_id, body.attachment_ids, body.speak,
        reasoning_mode=body.reasoning_mode, use_memory=body.use_memory, topic=body.topic,
    )
    first = await agen.__anext__()  # surfaces validation/ownership errors as proper HTTP errors

    async def events():
        try:
            yield f"data: {json.dumps(first, default=str)}\n\n"
            async for ev in agen:
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        finally:
            await agen.aclose()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations(
    request: Request,
    q: str | None = Query(None, max_length=200),
    pinned_only: bool = Query(False),
    owner: str = Depends(get_owner),
):
    return await asyncio.to_thread(container(request).repo.list_conversations, owner, 150, q, pinned_only)


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, request: Request, owner: str = Depends(get_owner)):
    repo = container(request).repo
    conv = await asyncio.to_thread(repo.get_conversation, owner, conversation_id)
    if not conv:
        raise NotFoundError("Conversation not found.")
    return {**conv, "messages": await asyncio.to_thread(repo.get_messages, conversation_id)}


@router.get("/conversations/{conversation_id}/export")
async def export_conversation(
    conversation_id: str,
    request: Request,
    format: str = Query("markdown", pattern=r"^(markdown|json)$"),
    owner: str = Depends(get_owner),
):
    repo = container(request).repo
    conv = await asyncio.to_thread(repo.get_conversation, owner, conversation_id)
    if not conv:
        raise NotFoundError("Conversation not found.")
    messages = await asyncio.to_thread(repo.get_messages, conversation_id)
    if format == "json":
        return {**conv, "messages": messages}
    lines = [f"# {conv['title']}", ""]
    if conv.get("topic"):
        lines += [f"**Topic:** {conv['topic']}", ""]
    for m in messages:
        role = "User" if m["role"] == "user" else "OmniAI"
        lines += [f"## {role}", "", m["content"], ""]
    return PlainTextResponse("\n".join(lines), media_type="text/markdown; charset=utf-8")


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(conversation_id: str, body: RenameRequest, request: Request, owner: str = Depends(get_owner)):
    updated = await asyncio.to_thread(
        container(request).repo.update_conversation,
        owner, conversation_id,
        title=body.title, pinned=body.pinned, topic=body.topic,
    )
    if not updated:
        raise NotFoundError("Conversation not found.")
    return updated


@router.post("/conversations/{conversation_id}/rewind")
async def rewind(conversation_id: str, request: Request, owner: str = Depends(get_owner)):
    """Remove the last turn and return its user message + attachment ids, so the client can regenerate."""
    out = await asyncio.to_thread(container(request).repo.rewind_last_turn, owner, conversation_id)
    if not out:
        raise NotFoundError("Nothing to regenerate.")
    return out


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, request: Request, owner: str = Depends(get_owner)):
    c = container(request)
    if not await asyncio.to_thread(c.repo.delete_conversation, owner, conversation_id):
        raise NotFoundError("Conversation not found.")
    if c.memory:
        await c.memory.delete_conversation_memory(owner, conversation_id)
