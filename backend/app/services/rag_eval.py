"""Retrieval evaluation: hit-rate@k and MRR over labelled questions.

A case passes at rank r if the r-th retrieved chunk contains `expected_substring` (case-insensitive)
and, when given, belongs to `expected_document_id`. This measures RETRIEVAL quality only; it does not
judge answer faithfulness.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    expected_substring: str = Field(..., min_length=1, max_length=500)
    expected_document_id: str | None = None


async def evaluate_retrieval(documents, owner: str, cases: list[EvalCase], k: int = 5) -> dict:
    results, hits, rr_sum = [], 0, 0.0
    for case in cases:
        retrieved = await documents.query(owner, case.question, top_k=k)
        rank = None
        for i, h in enumerate(retrieved, start=1):
            if case.expected_substring.lower() in h["text"].lower() and (
                    case.expected_document_id is None or h["doc_id"] == case.expected_document_id):
                rank = i
                break
        hits += rank is not None
        rr_sum += 1.0 / rank if rank else 0.0
        results.append({"question": case.question, "rank": rank, "top_score": retrieved[0]["score"] if retrieved else None})
    n = max(len(cases), 1)
    return {"cases": len(cases), "k": k, f"hit_rate@{k}": round(hits / n, 4), "mrr": round(rr_sum / n, 4),
            "details": results}
