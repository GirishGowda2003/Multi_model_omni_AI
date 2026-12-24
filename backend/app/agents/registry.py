"""Agent registry: the single source of truth for which agents exist and are enabled."""
from __future__ import annotations

from dataclasses import dataclass

from app.agents.base import BaseAgent
from app.schemas.common import AgentName, Modality


@dataclass(frozen=True)
class PlannedAgent:
    """Roadmap entry for an agent that is not implemented yet (shown as disabled in the UI)."""

    name: AgentName
    description: str
    modalities: list[Modality]
    phase: int


PLANNED: list[PlannedAgent] = [
    PlannedAgent(AgentName.IMAGE, "Image analysis, VQA and OCR.", [Modality.IMAGE], 3),
    PlannedAgent(AgentName.AUDIO, "Speech-to-text, audio Q&A and TTS.", [Modality.AUDIO], 4),
    PlannedAgent(AgentName.VIDEO, "Frame extraction and video understanding.", [Modality.VIDEO], 5),
    PlannedAgent(AgentName.RAG, "Document Q&A with ChromaDB retrieval.", [Modality.DOCUMENT], 6),
]


class AgentRegistry:
    def __init__(self, agents: list[BaseAgent]):
        self._agents = {a.name: a for a in agents}

    def get(self, name: AgentName) -> BaseAgent | None:
        return self._agents.get(name)

    def enabled(self) -> list[BaseAgent]:
        return list(self._agents.values())

    def enabled_names(self) -> list[AgentName]:
        return list(self._agents.keys())

    def supports(self, modality: Modality) -> bool:
        return any(modality in a.modalities for a in self._agents.values())

    def planned(self) -> list[PlannedAgent]:
        return [p for p in PLANNED if p.name not in self._agents]
