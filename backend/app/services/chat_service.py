from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, AsyncIterator

from langchain_core.messages import HumanMessage

from app.database.repository import Repository
from app.schemas.agents import AgentOutput
from app.schemas.chat import ChatResponse
from app.schemas.common import AgentName, Modality, StepStatus, TraceStep
from app.services.context_service import format_memory_context, pack_conversation_history
from app.utils.errors import AllAgentsFailedError, BadRequestError, NotFoundError
from app.utils.logging import request_id_ctx

logger = logging.getLogger(__name__)
HISTORY_WINDOW = 50  # expanded default history window


def infer_topic(message: str) -> str:
    """Lightweight topic label extracted from the opening user prompt."""
    clean = " ".join(message.strip().split())
    for prefix in ("can you ", "please ", "tell me about ", "explain ", "what is ", "what are ", "how to ", "how do i "):
        if clean.lower().startswith(prefix):
            clean = clean[len(prefix):]
            break
    clean = clean.rstrip("?.!:,;").strip()
    return (clean[:60].strip() or "General")


class ChatService:
    """Runs one conversational turn through the LangGraph workflow and persists it."""

    def __init__(
        self,
        graph,
        repo: Repository,
        uploads,
        documents,
        tts=None,
        max_attachments: int = 6,
        *,
        memory=None,
        settings=None,
    ):
        self.graph = graph
        self.repo = repo
        self.uploads = uploads
        self.documents = documents
        self.tts = tts
        self.max_attachments = max_attachments
        self.memory = memory
        self.settings = settings

    # -- preparation --------------------------------------------------------------------
    async def _prepare(
        self,
        owner: str,
        message: str,
        conversation_id: str | None,
        attachment_ids: list[str],
        *,
        reasoning_mode: str | None = None,
        use_memory: bool = True,
        topic: str | None = None,
    ):
        if len(attachment_ids) > self.max_attachments:
            raise BadRequestError(f"At most {self.max_attachments} attachments per message.")
        cid = conversation_id or uuid.uuid4().hex
        conv = await asyncio.to_thread(self.repo.get_or_create_conversation, owner, cid)
        if conv is None:  # id exists but is owned by someone else: indistinguishable from "missing"
            raise NotFoundError("Conversation not found.")
        if topic and topic.strip():
            updated = await asyncio.to_thread(self.repo.update_conversation, owner, cid, topic=topic.strip())
            if updated:
                conv = updated
        elif not conv.get("topic"):
            updated = await asyncio.to_thread(self.repo.update_conversation, owner, cid, topic=infer_topic(message))
            if updated:
                conv = updated

        attachments = []
        for aid in dict.fromkeys(attachment_ids):
            meta = await asyncio.to_thread(self.repo.get_upload, owner, aid)
            if not meta:
                raise NotFoundError(f"Attachment '{aid}' not found.")
            attachments.append({
                "id": meta["id"], "kind": meta["kind"], "filename": meta["filename"], "mime": meta["mime"]
            })

        # Load full history (bounded safety cap) and pack token-aware context window
        max_window = self.settings.history_window if self.settings else HISTORY_WINDOW
        token_budget = self.settings.context_token_budget if self.settings else 24000
        mode = reasoning_mode or (self.settings.reasoning_mode if self.settings else "balanced")
        all_stored = await asyncio.to_thread(self.repo.get_messages, cid, max(max_window * 2, 100))
        packed = pack_conversation_history(
            all_stored, message, max_window=max_window, token_budget=token_budget
        )

        # Pull semantically relevant long-term memory from ChromaDB (other chats or compacted turns)
        memory_hits: list[dict] = []
        if use_memory and self.memory and (not self.settings or self.settings.enable_chat_memory):
            memory_hits = await self.memory.search_memory(
                owner, message, exclude_conversation_id=cid
            )
        memory_context = format_memory_context(memory_hits, packed.digest)

        doc_count = len(await self.documents.list(owner)) if self.documents else 0
        state_in = {
            "request_id": request_id_ctx.get(),
            "conversation_id": cid,
            "owner_id": owner,
            "user_input": message,
            "attachments": attachments,
            "doc_count": doc_count,
            "reasoning_mode": mode,
            "memory_context": memory_context,
            "messages": [*packed.history_messages, HumanMessage(content=message)],
        }
        return cid, attachments, state_in, packed, memory_hits, conv

    # -- finalisation ---------------------------------------------------------------------
    async def _finalize(
        self,
        owner: str,
        cid: str,
        message: str,
        attachments: list[dict],
        state: dict,
        speak: bool,
        started: float,
        packed=None,
        memory_hits: list[dict] | None = None,
        conv: dict | None = None,
    ) -> ChatResponse:
        outputs = [AgentOutput.model_validate(o) for o in state.get("agent_outputs", [])]
        trace = [TraceStep.model_validate(t) for t in state.get("trace", [])]
        if not state.get("final_response"):
            errors = {o.agent.value: o.error for o in outputs if o.error}
            raise AllAgentsFailedError("No agent could complete the request.", details={"agent_errors": errors})
        response = state["final_response"]

        usage: dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        for u in state.get("usage", []):
            for k in usage:
                usage[k] += int(u.get(k, 0))
        citations = [c for o in outputs for c in o.metadata.get("citations", [])]
        approvals = [a for o in outputs for a in o.metadata.get("pending_approvals", [])]
        generated_files = [g for o in outputs for g in o.metadata.get("generated_files", [])]
        rag_hits = sum(int(o.metadata.get("chunks_retrieved", 0)) for o in outputs)
        context_stats = packed.stats(memory_hits=len(memory_hits or []), rag_hits=rag_hits) if packed else {}

        audio_id = None
        if speak and self.tts:
            try:
                audio_id = (await self.tts.speak_to_upload(owner, response))["id"]
                trace.append(TraceStep(node="text_to_speech", status=StepStatus.SUCCESS, detail="audio generated"))
            except Exception as exc:  # noqa: BLE001 - TTS is best-effort; the text answer still returns
                logger.warning("TTS failed: %s", exc)
                trace.append(TraceStep(node="text_to_speech", status=StepStatus.ERROR, detail=f"{type(exc).__name__}"))

        plan = state.get("plan", {})
        agents_used = [AgentName(o.agent) for o in outputs if o.status == StepStatus.SUCCESS]
        await asyncio.to_thread(self.repo.add_message, cid, "user", message, attachments=attachments)
        await asyncio.to_thread(
            self.repo.add_message,
            cid,
            "assistant",
            response,
            agents_used=[a.value for a in agents_used],
            trace=[t.model_dump(mode="json") for t in trace],
            usage=usage,
            meta={
                "citations": citations,
                "pending_approvals": approvals,
                "generated_files": generated_files,
                "audio_file_id": audio_id,
                "intent": plan.get("intent", ""),
                "context_stats": context_stats,
                "memory_hits": [
                    {"topic": h.get("topic"), "score": h.get("score"), "conversation_id": h.get("conversation_id")}
                    for h in (memory_hits or [])
                ],
                "reasoning_mode": state.get("reasoning_mode", "balanced"),
            },
        )
        await asyncio.to_thread(self.repo.set_title_if_default, cid, message.strip().splitlines()[0])
        await asyncio.to_thread(self.repo.add_agent_runs, [
            {
                "owner_id": owner, "conversation_id": cid, "agent": o.agent.value, "status": o.status.value,
                "latency_ms": o.latency_ms,
                "tokens": int((o.metadata.get("token_usage") or {}).get("total_tokens", 0)),
            }
            for o in outputs
        ])

        # Persist completed turn into ChromaDB chat-memory collection (best-effort)
        if self.memory:
            topic = (conv or {}).get("topic") or infer_topic(message)
            await self.memory.index_turn(owner, cid, message, response, topic=topic)

        return ChatResponse(
            conversation_id=cid,
            request_id=request_id_ctx.get(),
            response=response,
            intent=plan.get("intent", ""),
            modalities=[Modality(m) for m in state.get("modalities", [])],
            agents_used=agents_used,
            trace=trace,
            total_ms=round((time.perf_counter() - started) * 1000, 2),
            usage=usage,
            citations=citations,
            pending_approvals=approvals,
            audio_file_id=audio_id,
            context_stats=context_stats,
            generated_files=generated_files,
        )

    # -- public API -------------------------------------------------------------------------
    async def chat(
        self,
        owner: str,
        message: str,
        conversation_id: str | None = None,
        attachment_ids: list[str] | None = None,
        speak: bool = False,
        *,
        reasoning_mode: str | None = None,
        use_memory: bool = True,
        topic: str | None = None,
    ) -> ChatResponse:
        started = time.perf_counter()
        cid, attachments, state_in, packed, memory_hits, conv = await self._prepare(
            owner, message, conversation_id, attachment_ids or [],
            reasoning_mode=reasoning_mode, use_memory=use_memory, topic=topic,
        )
        state = await self.graph.ainvoke(state_in)
        return await self._finalize(owner, cid, message, attachments, state, speak, started, packed, memory_hits, conv)

    async def stream(
        self,
        owner: str,
        message: str,
        conversation_id: str | None = None,
        attachment_ids: list[str] | None = None,
        speak: bool = False,
        *,
        reasoning_mode: str | None = None,
        use_memory: bool = True,
        topic: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yields dict events: start | step | token | final | error. `step` events carry trace steps as they finish."""
        started = time.perf_counter()
        cid, attachments, state_in, packed, memory_hits, conv = await self._prepare(
            owner, message, conversation_id, attachment_ids or [],
            reasoning_mode=reasoning_mode, use_memory=use_memory, topic=topic,
        )
        state_in["stream"] = True
        yield {
            "type": "start",
            "conversation_id": cid,
            "request_id": request_id_ctx.get(),
            "context_stats": packed.stats(memory_hits=len(memory_hits)),
        }
        final_state: dict = {}
        seen_trace = 0
        try:
            async for mode, payload in self.graph.astream(state_in, stream_mode=["values", "custom"]):
                if mode == "custom":
                    yield payload
                else:
                    final_state = payload
                    trace = payload.get("trace", [])
                    for t in trace[seen_trace:]:
                        yield {"type": "step", "step": t}
                    seen_trace = len(trace)
            resp = await self._finalize(owner, cid, message, attachments, final_state, speak, started, packed, memory_hits, conv)
            yield {"type": "final", "response": resp.model_dump(mode="json")}
        except AllAgentsFailedError as exc:
            yield {"type": "error", "error": exc.code, "message": exc.message, "details": exc.details}
        except Exception as exc:  # noqa: BLE001
            logger.exception("stream failed")
            yield {
                "type": "error", "error": "internal_error", "message": "An unexpected error occurred.",
                "details": {"type": type(exc).__name__},
            }
