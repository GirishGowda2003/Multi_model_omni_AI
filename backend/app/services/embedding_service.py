"""Embeddings. `hf` = sentence-transformers (real semantic search); `hash` = deterministic
feature-hashing (lexical overlap only: no model download, used for tests and as a lightweight fallback)."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
from typing import Protocol

from app.config import Settings

logger = logging.getLogger(__name__)
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the and or of to in on for with is are was were be been it this that as at by from".split())


class EmbeddingService(Protocol):
    name: str

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbeddings:
    name = "hash"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = [0.0] * self.dim
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0  # signed hashing reduces collision bias
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class HFEmbeddings:
    name = "hf"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, only when selected

        self.model = SentenceTransformer(model_name)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = await asyncio.to_thread(self.model.encode, texts, normalize_embeddings=True, batch_size=32)
        return [v.tolist() for v in vecs]


def build_embedding_service(settings: Settings) -> EmbeddingService:
    mode = settings.embedding_provider
    if mode == "hash":
        return HashEmbeddings()
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        if mode == "hf":
            raise RuntimeError("OMNI_EMBEDDING_PROVIDER=hf requires 'pip install -r requirements-ml.txt'.")
        logger.warning("sentence-transformers not installed: using hash embeddings (lexical matching only). "
                       "Install requirements-ml.txt for semantic search.")
        return HashEmbeddings()
    return HFEmbeddings(settings.embedding_model)
