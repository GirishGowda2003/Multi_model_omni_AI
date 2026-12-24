"""ChromaDB semantic memory & Topic FAQ vector service.

Shares the same ChromaDB PersistentClient with DocumentService so all three
collections (documents, chat memory, topic FAQs) live cleanly together without
SQLite lock contention:
  - omni_documents_{embedder}   (managed by DocumentService)
  - omni_chat_memory_{embedder} (long-term conversational memory & semantic search)
  - omni_topic_qa_{embedder}    (Topic Companion Chatbot FAQ knowledge base)
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone

import chromadb

from app.config import Settings
from app.database.repository import Repository
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)
CHAT_MEMORY_COLLECTION = "omni_chat_memory"
TOPIC_QA_COLLECTION = "omni_topic_qa"


class MemoryService:
    def __init__(
        self,
        repo: Repository,
        embedder: EmbeddingService,
        settings: Settings,
        chroma_client: chromadb.ClientAPI,
        doc_collection=None,
    ):
        self.repo = repo
        self.embedder = embedder
        self.s = settings
        self.client = chroma_client
        self.doc_collection = doc_collection
        self.memory_col = self.client.get_or_create_collection(
            f"{CHAT_MEMORY_COLLECTION}_{embedder.name}", metadata={"hnsw:space": "cosine"}
        )
        self.faq_col = self.client.get_or_create_collection(
            f"{TOPIC_QA_COLLECTION}_{embedder.name}", metadata={"hnsw:space": "cosine"}
        )

    # -- chat memory vectors -----------------------------------------------------------
    async def index_turn(
        self,
        owner: str,
        conversation_id: str,
        user_text: str,
        assistant_text: str,
        *,
        topic: str | None = None,
    ) -> None:
        if not self.s.enable_chat_memory:
            return
        combined = f"User: {user_text.strip()}\nAssistant: {assistant_text.strip()}"
        if len(combined) < 8:
            return
        # Cap indexed passage length so embeddings stay sharp and focused
        doc_text = combined[:2400]
        try:
            vec = (await self.embedder.embed([doc_text]))[0]
            vid = f"turn:{conversation_id}:{uuid.uuid4().hex[:12]}"
            meta = {
                "owner_id": owner,
                "conversation_id": conversation_id,
                "role": "turn",
                "topic": (topic or "general")[:120],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            await asyncio.to_thread(
                self.memory_col.add, ids=[vid], embeddings=[vec], documents=[doc_text], metadatas=[meta]
            )
        except Exception as exc:  # noqa: BLE001 - memory indexing is best-effort
            logger.warning("Chat memory indexing failed: %s", exc)

    async def search_memory(
        self,
        owner: str,
        query: str,
        *,
        top_k: int | None = None,
        exclude_conversation_id: str | None = None,
        conversation_id: str | None = None,
        min_score: float = 0.12,
    ) -> list[dict]:
        k = self.s.memory_top_k if top_k is None else top_k
        if k <= 0 or not query.strip():
            return []
        try:
            total = await asyncio.to_thread(self.memory_col.count)
            if total == 0:
                return []
            where: dict = {"owner_id": owner}
            if conversation_id:
                where = {"$and": [{"owner_id": owner}, {"conversation_id": conversation_id}]}
            qv = (await self.embedder.embed([query]))[0]
            fetch_k = min(total, k + (4 if exclude_conversation_id else 0))

            def _q():
                return self.memory_col.query(
                    query_embeddings=[qv],
                    n_results=max(1, fetch_k),
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )

            res = await asyncio.to_thread(_q)
            hits: list[dict] = []
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                score = round(1.0 - float(dist), 4)
                if exclude_conversation_id and meta.get("conversation_id") == exclude_conversation_id:
                    continue
                if score < min_score:
                    continue
                hits.append({
                    "conversation_id": meta.get("conversation_id"),
                    "topic": meta.get("topic") or "general",
                    "role": meta.get("role") or "turn",
                    "created_at": meta.get("created_at") or "",
                    "text": doc,
                    "score": score,
                })
                if len(hits) >= k:
                    break
            return hits
        except Exception as exc:  # noqa: BLE001
            logger.warning("Chat memory search failed: %s", exc)
            return []

    async def delete_conversation_memory(self, owner: str, conversation_id: str) -> None:
        try:
            await asyncio.to_thread(
                self.memory_col.delete,
                where={"$and": [{"owner_id": owner}, {"conversation_id": conversation_id}]},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed deleting conversation memory vectors: %s", exc)

    async def clear_owner_memory(self, owner: str) -> None:
        try:
            await asyncio.to_thread(self.memory_col.delete, where={"owner_id": owner})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed clearing owner memory vectors: %s", exc)

    # -- topic FAQ vectors -------------------------------------------------------------
    async def add_faq(
        self,
        owner: str,
        topic: str,
        question: str,
        answer: str,
        *,
        conversation_id: str | None = None,
    ) -> dict:
        faq_id = uuid.uuid4().hex
        faq = await asyncio.to_thread(
            self.repo.create_faq,
            id=faq_id, owner_id=owner, topic=topic, question=question, answer=answer,
            conversation_id=conversation_id,
        )
        doc_text = f"Topic: {faq['topic']}\nQ: {faq['question']}\nA: {faq['answer']}"
        try:
            vec = (await self.embedder.embed([doc_text]))[0]
            await asyncio.to_thread(
                self.faq_col.add,
                ids=[faq_id],
                embeddings=[vec],
                documents=[doc_text],
                metadatas=[{
                    "owner_id": owner,
                    "faq_id": faq_id,
                    "topic": faq["topic"].lower(),
                    "question": faq["question"][:300],
                }],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("FAQ vector index failed (stored in SQL): %s", exc)
        return faq

    async def search_faqs(
        self, owner: str, query: str, *, topic: str | None = None, top_k: int = 5
    ) -> list[dict]:
        try:
            total = await asyncio.to_thread(self.faq_col.count)
            if total == 0:
                return []
            where: dict = {"owner_id": owner}
            if topic and topic.strip():
                where = {"$and": [{"owner_id": owner}, {"topic": topic.strip().lower()}]}
            qv = (await self.embedder.embed([query]))[0]

            def _q():
                return self.faq_col.query(
                    query_embeddings=[qv],
                    n_results=min(total, top_k),
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )

            res = await asyncio.to_thread(_q)
            hits = []
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
                hits.append({
                    "faq_id": meta.get("faq_id"),
                    "topic": meta.get("topic"),
                    "question": meta.get("question"),
                    "text": doc,
                    "score": round(1.0 - float(dist), 4),
                })
            return hits
        except Exception as exc:  # noqa: BLE001
            logger.warning("FAQ vector search failed: %s", exc)
            return []

    async def delete_faq(self, owner: str, faq_id: str) -> bool:
        ok = await asyncio.to_thread(self.repo.delete_faq, owner, faq_id)
        if not ok:
            return False
        try:
            await asyncio.to_thread(
                self.faq_col.delete, where={"$and": [{"owner_id": owner}, {"faq_id": faq_id}]}
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed deleting FAQ vector: %s", exc)
        return True

    # -- ChromaDB stats ----------------------------------------------------------------
    async def stats(self, owner: str) -> dict:
        def _count_owner(col):
            try:
                got = col.get(where={"owner_id": owner}, include=[])
                return len(got.get("ids") or [])
            except Exception:
                return 0

        doc_count = await asyncio.to_thread(_count_owner, self.doc_collection) if self.doc_collection else 0
        mem_count = await asyncio.to_thread(_count_owner, self.memory_col)
        faq_count = await asyncio.to_thread(_count_owner, self.faq_col)
        return {
            "engine": "ChromaDB",
            "embedding_backend": self.embedder.name,
            "embedding_model": self.s.embedding_model if self.embedder.name == "hf" else "signed-feature-hash-384",
            "distance_metric": "cosine",
            "storage_dir": self.s.chroma_dir,
            "chunk_size": self.s.chunk_size,
            "chunk_overlap": self.s.chunk_overlap,
            "total_vectors": doc_count + mem_count + faq_count,
            "collections": [
                {
                    "id": "documents",
                    "name": f"omni_documents_{self.embedder.name}",
                    "label": "Document chunks",
                    "vectors": doc_count,
                    "description": "Indexed PDF and DOCX passages for cited RAG answers.",
                },
                {
                    "id": "chat_memory",
                    "name": f"{CHAT_MEMORY_COLLECTION}_{self.embedder.name}",
                    "label": "Chat memory",
                    "vectors": mem_count,
                    "description": "Semantic recall vectors from past conversation turns.",
                },
                {
                    "id": "topic_qa",
                    "name": f"{TOPIC_QA_COLLECTION}_{self.embedder.name}",
                    "label": "Topic FAQ bank",
                    "vectors": faq_count,
                    "description": "Curated Q&A entries powering the Topic Companion Chatbot.",
                },
            ],
        }
