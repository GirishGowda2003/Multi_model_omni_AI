from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request

from app.api.deps import container
from app.config import Settings, get_settings
from app.schemas.chat import AgentsStatusResponse, AgentStatus, HealthResponse
from app.schemas.media import ApprovalDecision, SettingsUpdate
from app.services.genai_service import configured_image_providers
from app.tools.base import ToolContext
from app.utils.errors import ConflictError, NotFoundError
from app.utils.security import get_owner

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(status="ok", version=settings.app_version, environment=settings.environment)


@router.get("/agents/status", response_model=AgentsStatusResponse)
async def agents_status(request: Request, owner: str = Depends(get_owner)) -> AgentsStatusResponse:
    c = container(request)
    info = c.runtime.info()
    agents = [AgentStatus(name=a.name, description=a.description, modalities=a.modalities, enabled=True, phase=a.phase)
              for a in c.registry.enabled()]
    agents += [AgentStatus(name=p.name, description=p.description, modalities=p.modalities, enabled=False, phase=p.phase)
               for p in c.registry.planned()]
    return AgentsStatusResponse(llm_provider=info["provider"], llm_model=info["llm_model"], agents=agents)


@router.get("/settings")
async def get_runtime_settings(request: Request, owner: str = Depends(get_owner)):
    c = container(request)
    return {**c.runtime.info(), "embeddings": c.embedder.name, "stt_provider": c.settings.stt_provider,
            "tts_provider": c.settings.tts_provider, "tools": c.tools.names(),
            "database": c.engine.dialect.name, "environment": c.settings.environment,
            "configured_image_providers": configured_image_providers(c.settings)}


@router.put("/settings")
async def update_runtime_settings(body: SettingsUpdate, request: Request, owner: str = Depends(get_owner)):
    """Switches models / context settings for the server; model names restricted to OMNI_ALLOWED_MODELS."""
    c = container(request)
    data = body.model_dump(exclude_none=True)
    model_fields = {k: data.pop(k) for k in ("llm_model", "supervisor_model", "vision_model") if k in data}
    if model_fields:
        c.runtime.switch(**model_fields)
    for k, v in data.items():
        if hasattr(c.settings, k):
            setattr(c.settings, k, v)
    if "rag_top_k" in data:
        rag_name = next((a.name for a in c.registry.enabled() if a.name.value == "rag"), None)
        if rag_name is not None:
            rag = c.registry.get(rag_name)
            if rag is not None:
                rag.top_k = data["rag_top_k"]
    if any(k in data for k in ("max_output_tokens",)):
        c.runtime._models.pop("answer", None)
        c.runtime._models.pop("vision", None)
    return {
        **c.runtime.info(),
        "embeddings": c.embedder.name,
        "stt_provider": c.settings.stt_provider,
        "tts_provider": c.settings.tts_provider,
        "tools": c.tools.names(),
        "database": c.engine.dialect.name,
        "environment": c.settings.environment,
        "configured_image_providers": configured_image_providers(c.settings),
    }


@router.get("/dashboard")
async def dashboard(request: Request, owner: str = Depends(get_owner)):
    """Aggregated telemetry, ChromaDB status, recent conversations, and topic stats for the Dashboard."""
    c = container(request)
    counts = await asyncio.to_thread(c.repo.dashboard_counts, owner)
    usage_tot = await asyncio.to_thread(c.repo.usage_totals, owner)
    metrics = await asyncio.to_thread(c.repo.agent_stats, owner)
    recent_convs = await asyncio.to_thread(c.repo.list_conversations, owner, 8)
    topics = await asyncio.to_thread(c.repo.list_faq_topics, owner)
    chroma = await c.memory.stats(owner) if c.memory else {"engine": "ChromaDB", "total_vectors": 0, "collections": []}
    return {
        "counts": counts,
        "usage": usage_tot,
        "metrics": metrics,
        "recent_conversations": recent_convs,
        "topics": topics,
        "chromadb": chroma,
        "runtime": c.runtime.info(),
    }


@router.get("/usage")
async def usage(request: Request, owner: str = Depends(get_owner)):
    return await asyncio.to_thread(container(request).repo.usage_totals, owner)


@router.get("/metrics/agents")
async def agent_metrics(request: Request, owner: str = Depends(get_owner)):
    return await asyncio.to_thread(container(request).repo.agent_stats, owner)


# ---- human approval for sensitive tool calls ----------------------------------------------
@router.get("/approvals")
async def list_approvals(request: Request, status: str | None = "pending", owner: str = Depends(get_owner)):
    return await asyncio.to_thread(container(request).repo.list_approvals, owner, status)


@router.post("/approvals/{approval_id}/decision")
async def decide(approval_id: str, body: ApprovalDecision, request: Request, owner: str = Depends(get_owner)):
    c = container(request)
    ap = await asyncio.to_thread(c.repo.get_approval, owner, approval_id)
    if not ap:
        raise NotFoundError("Approval not found.")
    # atomic pending -> decided; a second concurrent/duplicate decision gets 409 and never re-executes the tool
    if not await asyncio.to_thread(c.repo.claim_approval, owner, approval_id, "approved" if body.approve else "denied"):
        raise ConflictError("This approval has already been decided.")
    summary = f"Denied: `{ap['tool']}` was not run."
    if body.approve:
        res = await c.tools.run_approved(ap, ToolContext(owner, ap["conversation_id"], c))
        await asyncio.to_thread(c.repo.finish_approval, approval_id, "approved" if res.status == "ok" else "failed", res.content)
        summary = (f"Approved: `{ap['tool']}` ran. Result: {res.content}" if res.status == "ok"
                   else f"Approved, but `{ap['tool']}` failed: {res.content}")
    if ap["conversation_id"] and await asyncio.to_thread(c.repo.get_conversation, owner, ap["conversation_id"]):
        await asyncio.to_thread(c.repo.add_message, ap["conversation_id"], "assistant", summary)
    return await asyncio.to_thread(c.repo.get_approval, owner, approval_id)
