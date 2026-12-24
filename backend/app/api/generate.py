"""Generative AI creation endpoints across Image, Audio, Video, and Document sections."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app.api.deps import container
from app.utils.security import get_owner

router = APIRouter(prefix="/api/generate", tags=["generate"])


class ImageGenRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=2500)
    style: str = Field("cinematic", pattern=r"^(cinematic|photorealistic|vivid|digital-art|minimal|3d-render|anime)$")
    aspect: str = Field("landscape", pattern=r"^(square|landscape|portrait)$")
    quality: str = Field("4k", pattern=r"^(standard|hd|4k)$")
    prompt_mode: str = Field("exact", pattern=r"^(exact|balanced|creative)$")
    verify_accuracy: bool | None = None
    rich_scene: bool = False
    seed: int | None = Field(None, ge=0, le=2_147_483_647)


class AudioGenRequest(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=3000)
    mode: str = Field("script", pattern=r"^(script|direct)$")


class VideoGenRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=2000)
    scene_count: int = Field(4, ge=2, le=6)


class DocumentGenRequest(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=4000)
    doc_type: str = Field("report", pattern=r"^(report|proposal|guide|summary|faq|readme)$")
    title: str | None = Field(None, max_length=120)
    index_in_chromadb: bool = True


@router.post("/image")
async def generate_image(body: ImageGenRequest, request: Request, owner: str = Depends(get_owner)):
    return await container(request).genai.generate_image(
        owner, body.prompt, style=body.style, aspect=body.aspect,
        quality=body.quality, rich_scene=body.rich_scene,
        prompt_mode=body.prompt_mode, verify_accuracy=body.verify_accuracy, seed=body.seed,
    )


@router.post("/audio")
async def generate_audio(body: AudioGenRequest, request: Request, owner: str = Depends(get_owner)):
    return await container(request).genai.generate_audio(
        owner, body.prompt, mode=body.mode
    )


@router.post("/video")
async def generate_video(body: VideoGenRequest, request: Request, owner: str = Depends(get_owner)):
    return await container(request).genai.generate_video(
        owner, body.prompt, scene_count=body.scene_count
    )


@router.post("/document")
async def generate_document(body: DocumentGenRequest, request: Request, owner: str = Depends(get_owner)):
    c = container(request)
    return await c.genai.generate_document(
        owner, body.prompt, doc_type=body.doc_type, title=body.title,
        index_in_chromadb=body.index_in_chromadb, documents=c.documents,
    )
