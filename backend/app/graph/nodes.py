"""Graph node implementations. Each node returns a partial state update and records a trace step."""
from __future__ import annotations

import logging
import time
from typing import Any, Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.agents.registry import AgentRegistry
from app.agents.supervisor import SupervisorAgent
from app.graph.state import RESET_MARKER, OmniState
from app.schemas.agents import AgentInput, AgentOutput, SupervisorPlan
from app.schemas.common import ChatTurn, Modality, StepStatus, TraceStep
from app.services.llm_service import LLMRuntime, text_of, usage_of

logger = logging.getLogger(__name__)

KIND_TO_MODALITY = {"image": Modality.IMAGE, "audio": Modality.AUDIO,
                    "video": Modality.VIDEO, "document": Modality.DOCUMENT}

FUSION_PROMPT = (
    "You are the response synthesizer of a multi-agent assistant. Several specialist agents each produced "
    "an analysis for the same user request. Write ONE coherent answer to the user's request using ONLY "
    "the information in the agent outputs. If the user asked for a comparison, compare explicitly. Keep "
    "source references (e.g. [1] or file names) that appear in the outputs. Do not invent facts."
)


def _step(node: str, status: StepStatus, start: float, detail: str = "", **meta: Any) -> dict:
    return TraceStep(node=node, status=status, detail=detail,
                     duration_ms=round((time.perf_counter() - start) * 1000, 2), metadata=meta).model_dump(mode="json")


def history_from_messages(messages: list) -> list[ChatTurn]:
    turns = []
    for m in messages:
        if isinstance(m, HumanMessage):
            turns.append(ChatTurn(role="user", content=str(m.content)))
        elif isinstance(m, AIMessage):
            turns.append(ChatTurn(role="assistant", content=str(m.content)))
    return turns


class GraphNodes:
    def __init__(self, registry: AgentRegistry, supervisor: SupervisorAgent, runtime: LLMRuntime):
        self.registry, self.supervisor, self.runtime = registry, supervisor, runtime

    # 1. Input Classifier ------------------------------------------------------------
    async def input_classifier(self, state: OmniState) -> dict:
        start = time.perf_counter()
        modalities: list[Modality] = []
        if state.get("user_input", "").strip():
            modalities.append(Modality.TEXT)
        for att in state.get("attachments", []):
            m = KIND_TO_MODALITY.get(att.get("kind", ""))
            if m and m not in modalities:
                modalities.append(m)
        unsupported = [m.value for m in modalities if not self.registry.supports(m)]
        return {
            "modalities": [m.value for m in modalities],
            "unsupported_modalities": unsupported,
            "agent_outputs": [RESET_MARKER],
            "usage": [RESET_MARKER],
            "trace": [RESET_MARKER, _step("input_classifier", StepStatus.SUCCESS, start,
                                          f"modalities={[m.value for m in modalities]}", unsupported=unsupported)],
            "draft_response": "", "final_response": "",
        }

    # 2. Supervisor --------------------------------------------------------------------
    async def supervisor_node(self, state: OmniState) -> dict:
        start = time.perf_counter()
        modalities = [Modality(m) for m in state.get("modalities", ["text"])]
        history = history_from_messages(state.get("messages", [])[:-1])
        plan = await self.supervisor.plan(state["user_input"], modalities, history,
                                          state.get("attachments", []), state.get("doc_count", 0))
        update: dict[str, Any] = {
            "plan": plan.model_dump(mode="json"),
            "trace": [_step("supervisor", StepStatus.SUCCESS, start, plan.intent,
                            agents=[a.value for a in plan.agents], reasoning=plan.reasoning)],
        }
        if plan.usage:
            update["usage"] = [{"source": "supervisor", **plan.usage}]
        return update

    def route_after_supervisor(self, state: OmniState) -> list[str]:
        plan = SupervisorPlan.model_validate(state["plan"])
        return [f"{a.value}_agent" for a in plan.agents if self.registry.get(a)] or ["text_agent"]

    # 3..7. Specialist agents ----------------------------------------------------------
    def make_agent_node(self, agent: BaseAgent) -> Callable[[OmniState], Awaitable[dict]]:
        async def node(state: OmniState) -> dict:
            start = time.perf_counter()
            plan = SupervisorPlan.model_validate(state["plan"])
            data = AgentInput(
                task=plan.tasks.get(agent.name.value, state["user_input"]),
                user_message=state["user_input"],
                history=history_from_messages(state.get("messages", [])[:-1]),
                modalities=[Modality(m) for m in state.get("modalities", ["text"])],
                context={"owner_id": state.get("owner_id", "anonymous"),
                         "conversation_id": state.get("conversation_id"),
                         "attachments": state.get("attachments", []),
                         "reasoning_mode": state.get("reasoning_mode", "balanced"),
                         "memory_context": state.get("memory_context", ""),
                         # token streaming only makes sense when this agent's text IS the answer
                         "stream": bool(state.get("stream")) and len(plan.agents) == 1},
            )
            out = await agent.run(data)
            update: dict[str, Any] = {
                "agent_outputs": [out.model_dump(mode="json")],
                "trace": [_step(f"{agent.name.value}_agent", out.status, start, out.error or f"{len(out.content)} chars",
                                latency_ms=out.latency_ms, **{k: v for k, v in out.metadata.items()
                                                              if k in ("token_usage", "tool_calls", "frames", "chunks_retrieved")})],
            }
            if out.metadata.get("token_usage"):
                update["usage"] = [{"source": agent.name.value, **out.metadata["token_usage"]}]
            return update
        return node

    # 9. Response Synthesizer ----------------------------------------------------------
    async def _fuse(self, request: str, ok: list[AgentOutput]) -> tuple[str, dict]:
        sections = "\n\n".join(f"## Output of the {o.agent.value} agent\n{o.content}" for o in ok)
        try:
            reply = await self.runtime.answer.ainvoke([
                SystemMessage(content=FUSION_PROMPT),
                HumanMessage(content=f"User request:\n{request}\n\n{sections}")])
            text = text_of(reply.content).strip()
            if text:
                return text, usage_of(reply)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fusion LLM failed (%s); falling back to concatenation", type(exc).__name__)
        return "\n\n".join(f"### {o.agent.value.title()} analysis\n{o.content}" for o in ok), {}

    async def response_synthesizer(self, state: OmniState) -> dict:
        start = time.perf_counter()
        outputs = [AgentOutput.model_validate(o) for o in state.get("agent_outputs", [])]
        ok = [o for o in outputs if o.status == StepStatus.SUCCESS]
        failed = [o for o in outputs if o.status == StepStatus.ERROR]
        usage_update: list[dict] = []
        fused = False
        if len(ok) == 1:
            body = ok[0].content
        elif ok:
            body, u = await self._fuse(state["user_input"], ok)
            fused = True
            if u:
                usage_update = [{"source": "synthesizer", **u}]
        else:
            body = ""
        notes = []
        if state.get("unsupported_modalities"):
            notes.append(f"> Note: I can't process **{', '.join(state['unsupported_modalities'])}** input, "
                         "so I only used the text of your message.")
        if ok and failed:
            notes.append("> Note: " + ", ".join(o.agent.value for o in failed) +
                         " agent failed; this answer may be incomplete.")
        draft = "\n\n".join([*notes, body]) if body else ""
        update: dict[str, Any] = {
            "draft_response": draft,
            "trace": [_step("response_synthesizer", StepStatus.SUCCESS if ok else StepStatus.ERROR, start,
                            f"{len(ok)} ok / {len(failed)} failed" + (" (fused)" if fused else ""))],
        }
        if usage_update:
            update["usage"] = usage_update
        return update

    # 10. Final Response ----------------------------------------------------------------
    async def final_response(self, state: OmniState) -> dict:
        start = time.perf_counter()
        draft = state.get("draft_response", "")
        return {"final_response": draft,
                "trace": [_step("final_response", StepStatus.SUCCESS if draft else StepStatus.ERROR, start)]}
