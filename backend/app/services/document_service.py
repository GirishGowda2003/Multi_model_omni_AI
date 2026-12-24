"""Document ingestion + retrieval: extract -> chunk -> embed -> ChromaDB (owner-scoped)."""
from __future__ import annotations

import asyncio
import logging
import uuid
from io import BytesIO

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.database.repository import Repository
from app.services.embedding_service import EmbeddingService
from app.services.upload_service import UploadService
from app.utils.errors import InvalidFileError, NotFoundError

logger = logging.getLogger(__name__)
MAX_CHARS = 3_000_000
MAX_CHUNKS = 4000
COLLECTION = "omni_documents"


def extract_pages(data: bytes, ext: str) -> list[tuple[int, str]]:
    """Returns [(page_number, text)]. DOCX has no fixed pages, so it is returned as page 1."""
    if ext == "pdf":
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted and not reader.decrypt(""):
                raise InvalidFileError("Password-protected PDFs are not supported.")
            pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
        except InvalidFileError:
            raise
        except (PyPdfError, ValueError, KeyError, OSError) as exc:
            raise InvalidFileError(f"PDF could not be read: {type(exc).__name__}") from exc
    elif ext == "docx":
        import docx

        try:
            d = docx.Document(BytesIO(data))
        except Exception as exc:  # noqa: BLE001 - python-docx raises various errors on corrupt files
            raise InvalidFileError(f"DOCX could not be read: {type(exc).__name__}") from exc
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        pages = [(1, "\n".join(parts).strip())]
    else:
        raise InvalidFileError(f"Unsupported document type '.{ext}'.")
    pages = [(n, t) for n, t in pages if t]
    if not pages:
        raise InvalidFileError("No extractable text found (is this a scanned document?).")
    if sum(len(t) for _, t in pages) > MAX_CHARS:
        raise InvalidFileError("Document is too large to index.")
    return pages


class DocumentService:
    def __init__(self, repo: Repository, uploads: UploadService, embedder: EmbeddingService, settings: Settings,
                 chroma_client: chromadb.ClientAPI | None = None):
        self.repo, self.uploads, self.embedder, self.s = repo, uploads, embedder, settings
        self.client = chroma_client or chromadb.PersistentClient(
            path=settings.chroma_dir, settings=ChromaSettings(anonymized_telemetry=False))
        # one collection per embedding backend, so switching embedders never mixes incompatible vectors
        self.collection = self.client.get_or_create_collection(
            f"{COLLECTION}_{embedder.name}", metadata={"hnsw:space": "cosine"})
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size,
                                                       chunk_overlap=settings.chunk_overlap)

    async def ingest(self, owner: str, upload: dict) -> dict:
        """Index an already-stored document upload. Idempotent per (owner, file content)."""
        for d in self.repo.list_documents(owner):
            if d["upload_id"] == upload["id"]:
                return d
        _, data = await asyncio.to_thread(self.uploads.read_bytes, owner, upload["id"])
        ext = upload["stored_name"].rsplit(".", 1)[-1]
        pages = await asyncio.to_thread(extract_pages, data, ext)
        texts, metas = [], []
        doc_id = uuid.uuid4().hex
        for page_no, text in pages:
            for piece in self.splitter.split_text(text):
                metas.append({"owner_id": owner, "doc_id": doc_id, "filename": upload["filename"],
                              "page": page_no, "chunk": len(texts)})
                texts.append(piece)
        if not texts:
            raise InvalidFileError("Document produced no indexable text.")
        if len(texts) > MAX_CHUNKS:
            raise InvalidFileError("Document is too large to index.")
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 64):
            vectors += await self.embedder.embed(texts[i:i + 64])
        ids = [f"{doc_id}:{i}" for i in range(len(texts))]

        def _add():
            for i in range(0, len(ids), 500):
                self.collection.add(ids=ids[i:i + 500], embeddings=vectors[i:i + 500],
                                    documents=texts[i:i + 500], metadatas=metas[i:i + 500])
        await asyncio.to_thread(_add)
        try:
            return await asyncio.to_thread(self.repo.create_document, id=doc_id, owner_id=owner,
                                           upload_id=upload["id"], filename=upload["filename"],
                                           pages=len(pages), chunks=len(texts))
        except Exception:
            await asyncio.to_thread(self.collection.delete, ids=ids)  # no orphan vectors if the DB write fails
            raise

    async def list(self, owner: str) -> list[dict]:
        return await asyncio.to_thread(self.repo.list_documents, owner)

    async def get(self, owner: str, doc_id: str) -> dict:
        d = await asyncio.to_thread(self.repo.get_document, owner, doc_id)
        if not d:
            raise NotFoundError("Document not found.")
        return d

    def doc_ids_for_uploads(self, owner: str, upload_ids: list[str]) -> list[str]:
        wanted = set(upload_ids)
        return [d["id"] for d in self.repo.list_documents(owner) if d["upload_id"] in wanted]

    async def query(self, owner: str, question: str, doc_ids: list[str] | None = None,
                    top_k: int | None = None) -> list[dict]:
        top_k = top_k or self.s.rag_top_k
        if doc_ids is not None and not doc_ids:
            return []
        where: dict = {"owner_id": owner}
        if doc_ids:
            where = {"$and": [{"owner_id": owner}, {"doc_id": {"$in": doc_ids}}]}
        qv = (await self.embedder.embed([question]))[0]

        def _q():
            total = self.collection.count()
            if total == 0:
                return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
            # Fetch a slightly wider candidate pool for hybrid semantic + lexical re-ranking
            fetch_k = min(total, max(top_k, top_k * 2))
            return self.collection.query(query_embeddings=[qv], n_results=fetch_k, where=where,
                                         include=["documents", "metadatas", "distances"])
        res = await asyncio.to_thread(_q)
        q_terms = {t for t in question.lower().split() if len(t) > 2}
        hits = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            vec_score = 1.0 - float(dist)
            if q_terms:
                tl = text.lower()
                overlap = sum(1 for t in q_terms if t in tl) / len(q_terms)
                score = round(min(1.0, vec_score * 0.85 + overlap * 0.15), 4)
            else:
                score = round(vec_score, 4)
            hits.append({"doc_id": meta["doc_id"], "filename": meta["filename"], "page": meta["page"],
                         "chunk": meta["chunk"], "text": text, "score": score,
                         "vector_score": round(vec_score, 4)})
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:top_k]

    async def delete(self, owner: str, doc_id: str) -> bool:
        doc = await asyncio.to_thread(self.repo.delete_document, owner, doc_id)
        if not doc:
            return False
        await asyncio.to_thread(self.collection.delete,
                                where={"$and": [{"owner_id": owner}, {"doc_id": doc_id}]})
        await asyncio.to_thread(self.uploads.delete, owner, doc["upload_id"])
        return True
