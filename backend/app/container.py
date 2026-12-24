"""Dependency wiring: builds every service/agent once at startup."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from app.agents.audio_agent import AudioAgent
from app.agents.image_agent import ImageAgent
from app.agents.rag_agent import RagAgent
from app.agents.registry import AgentRegistry
from app.agents.supervisor import SupervisorAgent
from app.agents.text_agent import TextAgent
from app.agents.video_agent import VideoAgent
from app.config import Settings
from app.database.repository import Repository
from app.database.session import init_db, make_engine
from app.graph.workflow import build_workflow
from app.services.audio_service import TTS, STT, TTSService, build_stt, build_tts
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService, build_embedding_service
from app.services.genai_service import GenAIService
from app.services.llm_service import LLMRuntime
from app.services.memory_service import MemoryService
from app.services.upload_service import UploadService
from app.tools.base import Tool, ToolExecutor
from app.tools.builtin import builtin_tools
from app.tools.mcp_loader import load_mcp_tools

logger = logging.getLogger(__name__)


@dataclass
class Container:
    settings: Settings
    engine: Any
    repo: Repository
    uploads: UploadService
    documents: DocumentService
    runtime: LLMRuntime
    tts: TTSService
    tools: ToolExecutor
    registry: AgentRegistry
    chat: ChatService
    embedder: EmbeddingService
    stt: STT
    memory: MemoryService | None = None
    genai: GenAIService | None = None


async def build_container(settings: Settings, *, answer_llm: BaseChatModel | None = None,
                          router_llm: BaseChatModel | None = None, vision_llm: BaseChatModel | None = None,
                          stt: STT | None = None, tts: TTS | None = None,
                          embedder: EmbeddingService | None = None, extra_tools: list[Tool] | None = None) -> Container:
    engine = make_engine(settings.database_url)
    repo = Repository(init_db(engine))
    uploads = UploadService(repo, settings)
    embedder = embedder or build_embedding_service(settings)
    documents = DocumentService(repo, uploads, embedder, settings)
    memory = MemoryService(repo, embedder, settings, documents.client, documents.collection)
    runtime = LLMRuntime(settings, answer=answer_llm, router=router_llm, vision=vision_llm)
    stt = stt or build_stt(settings)
    tts_service = TTSService(tts or build_tts(settings), uploads, settings)
    genai = GenAIService(runtime, uploads, tts_service, settings)

    tools_list = builtin_tools() + (extra_tools or [])
    tools_list += await load_mcp_tools(settings, {t.name for t in tools_list})
    executor = ToolExecutor(tools_list, repo)

    registry = AgentRegistry([
        TextAgent(runtime, settings, executor),
        ImageAgent(runtime, uploads),
        AudioAgent(runtime, uploads, stt),
        VideoAgent(runtime, uploads, settings),
        RagAgent(runtime, documents, settings.rag_top_k),
    ])
    supervisor = SupervisorAgent(
        runtime, registry,
        history_turns=settings.supervisor_history_turns,
        turn_chars=settings.supervisor_turn_chars,
    )
    graph = build_workflow(registry, supervisor, runtime)
    chat = ChatService(
        graph, repo, uploads, documents, tts_service, settings.max_attachments_per_message,
        memory=memory, settings=settings,
    )
    c = Container(
        settings, engine, repo, uploads, documents, runtime, tts_service, executor,
        registry, chat, embedder, stt, memory, genai,
    )
    executor.services = c
    for a in registry.enabled():
        if isinstance(a, TextAgent):
            a.services = c
    logger.info("Container ready: agents=%s tools=%s embeddings=%s", [a.value for a in registry.enabled_names()],
                executor.names(), embedder.name)
    return c
