from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, File, Request, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import container, save_upload
from app.schemas.media import UploadOut
from app.utils.errors import NotFoundError
from app.utils.files import sanitize_filename
from app.utils.security import get_owner

router = APIRouter(prefix="/api", tags=["files"])


@router.post("/uploads", response_model=UploadOut, status_code=201)
async def upload(request: Request, file: UploadFile = File(...), owner: str = Depends(get_owner)) -> UploadOut:
    """Store a validated file and return its id for use in /api/chat `attachment_ids`.
    Documents (PDF/DOCX) are indexed for retrieval immediately."""
    c = container(request)
    meta = await save_upload(c, owner, file)
    out = UploadOut(id=meta["id"], kind=meta["kind"], filename=meta["filename"], mime=meta["mime"], size=meta["size"])
    if meta["kind"] == "document":
        try:
            doc = await c.documents.ingest(owner, meta)
        except Exception:
            await asyncio.to_thread(c.uploads.delete, owner, meta["id"])  # don't keep unusable documents
            raise
        out.document_id, out.pages, out.chunks = doc["id"], doc["pages"], doc["chunks"]
    return out


@router.get("/files/{file_id}")
async def download(file_id: str, request: Request, owner: str = Depends(get_owner)):
    c = container(request)
    meta = await asyncio.to_thread(c.uploads.get_meta, owner, file_id)
    path = c.uploads.path_of(owner, meta)
    if not path.exists():
        raise NotFoundError("File not found.")
    inline = meta["kind"] in ("image", "audio", "video")
    return FileResponse(path, media_type=meta["mime"], filename=sanitize_filename(meta["filename"]),
                        content_disposition_type="inline" if inline else "attachment",
                        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"})


@router.delete("/files/{file_id}", status_code=204)
async def delete_file(file_id: str, request: Request, owner: str = Depends(get_owner)):
    c = container(request)
    docs = [d for d in await c.documents.list(owner) if d["upload_id"] == file_id]
    if docs:  # a file backing an indexed document must be removed through the document so vectors go too
        await c.documents.delete(owner, docs[0]["id"])
        return
    if not await asyncio.to_thread(c.uploads.delete, owner, file_id):
        raise NotFoundError("File not found.")
