from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

from app.schemas.agents import AgentInput, AgentOutput
from app.schemas.common import AgentName, Modality, StepStatus

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    name: AgentName
    description: str
    modalities: list[Modality]
    phase: int  # roadmap phase in which this agent becomes available

    @abstractmethod
    async def _run(self, data: AgentInput) -> AgentOutput: ...

    async def run(self, data: AgentInput) -> AgentOutput:
        """Execute with timing and uniform error handling: agents never raise into the graph."""
        start = time.perf_counter()
        try:
            out = await self._run(data)
        except Exception as exc:  # noqa: BLE001 - boundary: convert to a structured failure
            logger.exception("Agent %s failed", self.name.value)
            out = AgentOutput(agent=self.name, status=StepStatus.ERROR, error=f"{type(exc).__name__}: {exc}")
        out.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return out
