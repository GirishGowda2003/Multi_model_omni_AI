"""Supervisor agent: understands intent and decides which specialist agents to run.

Safety properties (all unit-tested):
  * The LLM may only choose agents that are enabled; others are dropped.
  * Malformed output or an LLM failure falls back to the text agent instead of failing the request.
  * Guardrail: every attached modality that has an enabled agent is routed to it, even if the LLM forgot.
"""
from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.agents.registry import AgentRegistry
from app.schemas.agents import SupervisorPlan
from app.schemas.common import AgentName, ChatTurn, Modality
from app.services.llm_service import SUPERVISOR_MARKER, LLMRuntime, extract_json, text_of, usage_of

logger = logging.getLogger(__name__)

MODALITY_AGENT = {Modality.IMAGE: AgentName.IMAGE, Modality.AUDIO: AgentName.AUDIO,
                  Modality.VIDEO: AgentName.VIDEO, Modality.DOCUMENT: AgentName.RAG}

ROUTER_PROMPT = """{marker}
You are the supervisor of a multi-agent assistant. Decide which specialist agents handle the user's request.

Available agents:
{agents}

Input modalities present in this request: {modalities}
Attachments: {attachments}
Indexed documents the user has previously uploaded: {doc_count}

Rules:
- Choose ONLY from the available agent names above; use as few agents as needed.
- Attached images/audio/video/documents must be handled by the matching agent.
- Use "rag" for questions about the user's uploaded documents, even without a new attachment, when indexed documents exist.
- For plain conversation, writing, arithmetic or general knowledge, choose "text".
- If several agents are needed, list them in execution order and give each a "tasks" instruction.
- Respond with ONLY a JSON object, no prose, in exactly this shape:
{{"intent": "<one sentence>", "agents": ["<name>", ...], "reasoning": "<short>", "tasks": {{"<name>": "<instruction for that agent>"}}}}
"""


class SupervisorAgent:
    def __init__(self, runtime: LLMRuntime, registry: AgentRegistry, *,
                 history_turns: int = 10, turn_chars: int = 800):
        self.runtime = runtime
        self.registry = registry
        self.history_turns = history_turns
        self.turn_chars = turn_chars

    def _fallback(self, message: str, why: str) -> SupervisorPlan:
        logger.warning("Supervisor fallback to text agent: %s", why)
        return SupervisorPlan(intent="General request (fallback routing)", agents=[AgentName.TEXT],
                              reasoning=f"fallback: {why}", tasks={AgentName.TEXT.value: message})

    def _enforce_modalities(self, plan: SupervisorPlan, modalities: list[Modality]) -> SupervisorPlan:
        agents = list(plan.agents)
        added = []
        for m in modalities:
            a = MODALITY_AGENT.get(m)
            if a and self.registry.get(a) and a not in agents:
                agents.append(a)
                added.append(a.value)
        if not added:
            return plan
        reasoning = f"{plan.reasoning} [guardrail added: {', '.join(added)}]".strip()
        return plan.model_copy(update={"agents": agents, "reasoning": reasoning})

    async def plan(self, message: str, modalities: list[Modality], history: list[ChatTurn],
                   attachments: list[dict] | None = None, doc_count: int = 0) -> SupervisorPlan:
        attachments = attachments or []
        agents_desc = "\n".join(f'- "{a.name.value}": {a.description}' for a in self.registry.enabled())
        att_desc = ", ".join(f"{a['kind']} ({a.get('filename', '?')})" for a in attachments) or "none"
        system = ROUTER_PROMPT.format(marker=SUPERVISOR_MARKER, agents=agents_desc,
                                      modalities=", ".join(m.value for m in modalities),
                                      attachments=att_desc, doc_count=doc_count)
        recent = "\n".join(
            f"{t.role}: {t.content[:self.turn_chars]}" for t in history[-self.history_turns:]
        ) or "(none)"
        user = f"Recent conversation:\n{recent}\n\nCurrent user message:\n{message}"
        try:
            reply = await self.runtime.router.ainvoke([SystemMessage(content=system), HumanMessage(content=user)])
            plan = SupervisorPlan.model_validate(extract_json(text_of(reply.content)))
            plan.usage = usage_of(reply)
        except (json.JSONDecodeError, ValidationError) as exc:
            plan = self._fallback(message, f"unparseable routing output ({type(exc).__name__})")
        except Exception as exc:  # noqa: BLE001 - LLM/network failure must not kill the request
            plan = self._fallback(message, f"routing LLM call failed ({type(exc).__name__})")

        enabled = set(self.registry.enabled_names())
        kept = [a for a in dict.fromkeys(plan.agents) if a in enabled]
        if not kept:
            plan = self._fallback(message, "router selected no enabled agent")
        else:
            plan = plan.model_copy(update={"agents": kept})
        return self._enforce_modalities(plan, modalities)
