from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class UploadOut(BaseModel):
    id: str
    kind: str
    filename: str
    mime: str
    size: int
    document_id: str | None = None
    pages: int | None = None
    chunks: int | None = None


class AnalysisResponse(BaseModel):
    upload_id: str
    agent: str
    answer: str
    latency_ms: float
    usage: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TranscribeResponse(BaseModel):
    upload_id: str
    text: str
    language: str | None = None
    duration_s: float | None = None


class AudioAskResponse(BaseModel):
    upload_id: str
    transcript: str
    answer: str
    audio_file_id: str | None = None


class DocumentOut(BaseModel):
    id: str
    upload_id: str
    filename: str
    pages: int
    chunks: int


class DocumentQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(None, max_length=50)
    top_k: int = Field(5, ge=1, le=20)


class DocumentQueryResponse(BaseModel):
    answer: str
    citations: list[dict]


class ConversationOut(BaseModel):
    id: str
    title: str
    topic: str | None = None
    pinned: bool = False
    message_count: int = 0
    preview: str = ""
    created_at: Any
    updated_at: Any


class RenameRequest(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=200)
    pinned: bool | None = None
    topic: str | None = Field(None, max_length=120)


class SettingsUpdate(BaseModel):
    llm_model: str | None = None
    supervisor_model: str | None = None
    vision_model: str | None = None
    history_window: int | None = Field(None, ge=4, le=200)
    context_token_budget: int | None = Field(None, ge=2000, le=128000)
    max_output_tokens: int | None = Field(None, ge=256, le=32768)
    reasoning_mode: str | None = Field(None, pattern=r"^(concise|balanced|deep)$")
    rag_top_k: int | None = Field(None, ge=1, le=20)
    memory_top_k: int | None = Field(None, ge=0, le=20)
    enable_chat_memory: bool | None = None
    image_gen_provider: str | None = Field(None, pattern=r"^(auto|openai|huggingface|openai_compatible|pollinations|local)$")
    image_prompt_mode: str | None = Field(None, pattern=r"^(exact|balanced|creative)$")
    image_verify_accuracy: bool | None = None
    image_max_attempts: int | None = Field(None, ge=1, le=3)
    image_min_accuracy_score: int | None = Field(None, ge=1, le=10)


class ApprovalDecision(BaseModel):
    approve: bool
