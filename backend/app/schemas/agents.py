"""Structured inputs/outputs shared by all agents and the supervisor."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import AgentName, ChatTurn, Modality, StepStatus


class AgentInput(BaseModel):
    task: str = Field(..., description="What this agent should do, phrased by the supervisor.")
    user_message: str
    history: list[ChatTurn] = Field(default_factory=list)
    modalities: list[Modality] = Field(default_factory=lambda: [Modality.TEXT])
    context: dict[str, Any] = Field(default_factory=dict)


class AgentOutput(BaseModel):
    agent: AgentName
    status: StepStatus
    content: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class SupervisorPlan(BaseModel):
    """The supervisor's routing decision."""

    intent: str = Field(..., description="One-sentence description of what the user wants.")
    agents: list[AgentName] = Field(..., min_length=1, description="Agents to run, in order.")
    reasoning: str = ""
    # Per-agent task instruction; falls back to the raw user message when absent.
    tasks: dict[str, str] = Field(default_factory=dict)
    usage: dict[str, int] = Field(default_factory=dict)  # filled by the supervisor, not by the LLM
