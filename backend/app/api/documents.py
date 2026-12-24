from __future__ import annotations

from fastapi import APIRouter, Depends, File, Request, UploadFile
from pydantic import BaseModel, Field

from app.api.deps import container, run_direct, save_upload
from app.schemas.common import AgentName
from app.schemas.media import DocumentOut, DocumentQueryRequest, DocumentQueryResponse
from app.services.rag_eval import EvalCase, evaluate_retrieval
from app.utils.errors import NotFoundError
from app.utils.security import get_owner

router = APIRouter(prefix="/api/documents", tags=["documents"])


class EvalRequest(BaseModel):
    cases: list[EvalCase] = Field(..., min_length=1, max_length=100)
    k: int = Field(5, ge=1, le=20)


@router.post("/upload", response_model=DocumentOut, status_code=201)
async def upload_document(request: Request, file: UploadFile = File(...), owner: str = Depends(get_owner)):
    c = container(request)
    meta = await save_upload(c, owner, file, "document")
    try:
        doc = await c.documents.ingest(owner, meta)
    except Exception:
        import asyncio
        await asyncio.to_thread(c.uploads.delete, owner, meta["id"])
        raise
    return DocumentOut(**{k: doc[k] for k in ("id", "upload_id", "filename", "pages", "chunks")})


@router.get("", response_model=list[DocumentOut])
async def list_documents(request: Request, owner: str = Depends(get_owner)):
    return await container(request).documents.list(owner)


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: str, request: Request, owner: str = Depends(get_owner)):
    if not await container(request).documents.delete(owner, document_id):
        raise NotFoundError("Document not found.")


@router.post("/query", response_model=DocumentQueryResponse)
async def query_documents(body: DocumentQueryRequest, request: Request, owner: str = Depends(get_owner)):
    c = container(request)
    if body.document_ids:
        for d in body.document_ids:  # ownership check: unknown/foreign ids are indistinguishable from missing
            await c.documents.get(owner, d)
        atts = [{"id": (await c.documents.get(owner, d))["upload_id"], "kind": "document", "filename": ""}
                for d in body.document_ids]
    else:
        atts = []
    c.registry.get(AgentName.RAG).top_k = body.top_k
    out = await run_direct(c, AgentName.RAG, owner, body.question, extra_attachments=atts)
    return DocumentQueryResponse(answer=out.content, citations=out.metadata.get("citations", []))


@router.post("/evaluate")
async def evaluate(body: EvalRequest, request: Request, owner: str = Depends(get_owner)):
    """Retrieval-quality metrics (hit-rate@k, MRR) over your own labelled questions."""
    return await evaluate_retrieval(container(request).documents, owner, body.cases, body.k)
