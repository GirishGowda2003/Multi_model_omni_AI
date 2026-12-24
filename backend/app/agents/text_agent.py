from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_stream_writer

from app.agents.base import BaseAgent
from app.config import Settings
from app.schemas.agents import AgentInput, AgentOutput
from app.schemas.common import AgentName, Modality, StepStatus
from app.services.llm_service import LLMRuntime, text_of, usage_of
from app.tools.base import ToolContext, ToolExecutor

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are OmniAI's advanced multimodal assistant, designed for GPT-class accuracy, clarity, and creativity. "
    "Answer questions thoroughly, synthesize context across the full conversation history and any "
    "retrieved ChromaDB memory, follow instructions carefully, and use clean Markdown (headings, "
    "bullet points, tables, or fenced code blocks) when it improves readability. "
    "Be honest when uncertain instead of guessing. You have tools including **generate_image**, "
    "**generate_audio**, **generate_video**, and **generate_document** — whenever the user asks you to "
    "create, draw, design, or generate an image, audio clip, video, or document, call the matching tool "
    "immediately! When calling **generate_image**, pass the user's FULL exact visual requirements "
    "(all subjects, counts, actions, setting, mood) with prompt_mode='exact' unless they ask for extra "
    "creative embellishment. Never output fake markdown image links like `sandbox:/...` (the UI displays "
    "generated files automatically), and honestly report any accuracy_score, missing_elements, or provider "
    "note returned by the tool (especially if provider is 'local_preview'). Use the calculator for arithmetic. "
    "Some tools need human approval: if a tool result says approval is required, tell the user the action "
    "is pending their approval and do not claim it was done."
)

REASONING_HINTS = {
    "concise": "Response style: Concise and direct. Lead with the answer and keep explanations tight.",
    "balanced": "Response style: Clear, well-structured, and thorough without unnecessary fluff.",
    "deep": (
        "Response style: Deep analytical mode. Think through edge cases, tradeoffs, assumptions, "
        "and step-by-step reasoning before concluding with a crisp summary."
    ),
}


def _add_usage(total: dict, u: dict) -> None:
    for k, v in u.items():
        total[k] = total.get(k, 0) + v


class TextAgent(BaseAgent):
    name = AgentName.TEXT
    description = "General Q&A, summarization, writing, conversation, arithmetic and utility tools."
    modalities = [Modality.TEXT]
    phase = 1

    def __init__(self, runtime: LLMRuntime, settings: Settings, tools: ToolExecutor | None = None, services=None):
        self.runtime, self.settings, self.tools, self.services = runtime, settings, tools, services

    async def _call(self, model, messages, stream: bool):
        writer = None
        if stream:
            try:
                writer = get_stream_writer()
            except Exception:  # noqa: BLE001 - not running inside a streaming graph
                writer = None
        full = None
        async for chunk in model.astream(messages):
            full = chunk if full is None else full + chunk
            if writer and isinstance(chunk.content, str) and chunk.content:
                writer({"type": "token", "agent": "text", "text": chunk.content})
        if full is None:
            raise RuntimeError("model returned no output")
        return full

    async def _run(self, data: AgentInput) -> AgentOutput:
        llm = self.runtime.answer
        use_tools = bool(self.tools and self.tools.tools)
        model = llm.bind_tools(self.tools.bindings()) if use_tools else llm
        mode = data.context.get("reasoning_mode") or self.settings.reasoning_mode
        system_parts = [SYSTEM_PROMPT, REASONING_HINTS.get(mode, REASONING_HINTS["balanced"])]
        memory_block = (data.context.get("memory_context") or "").strip()
        if memory_block:
            system_parts.append(memory_block)
        messages = [SystemMessage(content="\n\n".join(system_parts))]
        for turn in data.history:
            messages.append((HumanMessage if turn.role == "user" else AIMessage)(content=turn.content))
        prompt = data.user_message
        if data.task and data.task.strip() and data.task.strip() != data.user_message.strip():
            prompt = f"{data.user_message}\n\n(Task note from supervisor: {data.task})"
        messages.append(HumanMessage(content=prompt))

        ctx = ToolContext(owner_id=data.context.get("owner_id", "anonymous"),
                          conversation_id=data.context.get("conversation_id"), services=self.services)
        stream = bool(data.context.get("stream"))
        usage: dict = {}
        tool_log: list[dict] = []
        approvals: list[dict] = []
        generated_files: list[dict] = []
        reply = None
        for round_no in range(self.settings.max_tool_rounds + 1):
            reply = await self._call(model, messages, stream)
            _add_usage(usage, usage_of(reply))
            calls = getattr(reply, "tool_calls", None) or []
            if not calls or not use_tools or round_no == self.settings.max_tool_rounds:
                break
            messages.append(reply)
            for call in calls:
                res = await self.tools.execute(call["name"], call.get("args") or {}, ctx)
                tool_log.append({"tool": res.tool, "args": res.args, "status": res.status})
                if res.status == "pending_approval":
                    approvals.append({"id": res.approval_id, "tool": res.tool, "args": res.args})
                elif res.status == "ok" and res.content.startswith("{"):
                    try:
                        import json as _json
                        parsed = _json.loads(res.content)
                        if parsed.get("generated_kind") and parsed.get("upload_id"):
                            generated_files.append(parsed)
                    except ValueError:
                        pass
                messages.append(ToolMessage(content=res.content, tool_call_id=call["id"]))
        content = text_of(reply.content).strip()
        if not content:
            content = ("I couldn't finish that request with the available tools."
                       if not approvals else "That action needs your approval before I can proceed.")
        meta: dict = {}
        if usage:
            meta["token_usage"] = usage
        if tool_log:
            meta["tool_calls"] = tool_log
        if approvals:
            meta["pending_approvals"] = approvals
        if generated_files:
            meta["generated_files"] = generated_files
        return AgentOutput(agent=self.name, status=StepStatus.SUCCESS, content=content, metadata=meta)
