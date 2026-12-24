"""Dedicated per-modality endpoints (image / audio / video). Each runs one agent directly."""
from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app.api.deps import container, run_direct, save_upload
from app.schemas.common import AgentName
from app.schemas.media import AnalysisResponse, AudioAskResponse, TranscribeResponse
from app.utils.errors import BadRequestError
from app.utils.security import get_owner

router = APIRouter(prefix="/api", tags=["modalities"])
Question = Annotated[str, Form(max_length=4000)]


def _analysis(meta: dict, out, agent: str) -> AnalysisResponse:
    md = dict(out.metadata)
    usage = md.pop("token_usage", {})
    md.pop("transcript", None)
    return AnalysisResponse(upload_id=meta["id"], agent=agent, answer=out.content, latency_ms=out.latency_ms,
                            usage=usage, metadata=md)


@router.post("/image/analyze", response_model=AnalysisResponse)
async def analyze_image(request: Request, file: UploadFile = File(...),
                        question: Question = "Describe this image in detail, list the objects you see, and transcribe any text.",
                        owner: str = Depends(get_owner)):
    c = container(request)
    meta = await save_upload(c, owner, file, "image")
    return _analysis(meta, await run_direct(c, AgentName.IMAGE, owner, question, meta), "image")


@router.post("/audio/transcribe", response_model=TranscribeResponse)
async def transcribe(request: Request, file: UploadFile = File(...), owner: str = Depends(get_owner)):
    c = container(request)
    meta = await save_upload(c, owner, file, "audio")
    _, raw = await asyncio.to_thread(c.uploads.read_bytes, owner, meta["id"])
    t = await c.stt.transcribe(meta["filename"], raw)
    return TranscribeResponse(upload_id=meta["id"], text=t.text, language=t.language, duration_s=t.duration_s)


@router.post("/audio/ask", response_model=AudioAskResponse)
async def audio_ask(request: Request, file: UploadFile = File(...),
                    question: Question = "Summarize this audio.", speak: Annotated[bool, Form()] = False,
                    owner: str = Depends(get_owner)):
    c = container(request)
    meta = await save_upload(c, owner, file, "audio")
    out = await run_direct(c, AgentName.AUDIO, owner, question, meta)
    audio_id = None
    if speak:
        audio_id = (await c.tts.speak_to_upload(owner, out.content))["id"]
    return AudioAskResponse(upload_id=meta["id"], transcript=out.metadata.get("transcript", ""),
                            answer=out.content, audio_file_id=audio_id)


@router.post("/video/analyze", response_model=AnalysisResponse)
async def analyze_video(request: Request, file: UploadFile = File(...),
                        question: Question = "Summarize this video and identify the important activities.",
                        owner: str = Depends(get_owner)):
    c = container(request)
    meta = await save_upload(c, owner, file, "video")
    return _analysis(meta, await run_direct(c, AgentName.VIDEO, owner, question, meta), "video")
