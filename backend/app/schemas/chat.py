from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.common import AgentName, Modality, TraceStep


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=32000)
    conversation_id: str | None = Field(
        None, pattern=r"^[A-Za-z0-9_-]{8,64}$", description="Omit to start a new conversation."
    )
    attachment_ids: list[str] = Field(default_factory=list, max_length=8,
                                      description="Ids returned by POST /api/uploads.")
    speak: bool = Field(False, description="Also return a text-to-speech audio file of the answer.")
    reasoning_mode: str | None = Field(None, pattern=r"^(concise|balanced|deep)$")
    use_memory: bool = Field(True, description="Recall semantically relevant turns from ChromaDB.")
    topic: str | None = Field(None, max_length=120)


class ChatResponse(BaseModel):
    conversation_id: str
    request_id: str
    response: str
    intent: str = ""
    modalities: list[Modality]
    agents_used: list[AgentName]
    trace: list[TraceStep]
    total_ms: float
    usage: dict[str, int] = Field(default_factory=dict)
    citations: list[dict] = Field(default_factory=list)
    pending_approvals: list[dict] = Field(default_factory=list)
    audio_file_id: str | None = None
    context_stats: dict = Field(default_factory=dict)
    generated_files: list[dict] = Field(default_factory=list)


class AgentStatus(BaseModel):
    name: AgentName
    description: str
    modalities: list[Modality]
    enabled: bool
    phase: int


class AgentsStatusResponse(BaseModel):
    llm_provider: str
    llm_model: str
    agents: list[AgentStatus]


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
