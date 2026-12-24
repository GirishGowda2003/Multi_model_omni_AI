from __future__ import annotations

from fastapi import Request, UploadFile

from app.container import Container
from app.schemas.agents import AgentInput
from app.schemas.common import AgentName, Modality, StepStatus
from app.services.upload_service import read_limited
from app.utils.errors import BadRequestError, OmniError


def container(request: Request) -> Container:
    return request.app.state.container


async def save_upload(c: Container, owner: str, file: UploadFile, expect_kind: str | None = None) -> dict:
    """Read with a hard size cap, validate by content, store, and enforce the endpoint's expected kind."""
    data = await read_limited(file, c.uploads.absolute_max_bytes)
    meta = await c.uploads.save(owner, file.filename or "upload", data)
    if expect_kind and meta["kind"] != expect_kind:
        await __import__("asyncio").to_thread(c.uploads.delete, owner, meta["id"])
        raise BadRequestError(f"This endpoint accepts {expect_kind} files, but the upload is a {meta['kind']} file.")
    return meta


async def run_direct(c: Container, agent: AgentName, owner: str, message: str, upload: dict | None = None,
                     extra_attachments: list[dict] | None = None):
    """Run one specialist agent outside the graph (used by the dedicated /api/<modality>/* endpoints)."""
    a = c.registry.get(agent)
    atts = ([{"id": upload["id"], "kind": upload["kind"], "filename": upload["filename"]}] if upload else [])
    atts += extra_attachments or []
    kinds = {x["kind"] for x in atts}
    out = await a.run(AgentInput(
        task=message, user_message=message,
        modalities=[Modality.TEXT, *(Modality(k) for k in kinds)],
        context={"owner_id": owner, "attachments": atts, "stream": False}))
    if out.status != StepStatus.SUCCESS:
        raise OmniError(out.error or "Agent failed.", details={"agent": agent.value})
    return out
