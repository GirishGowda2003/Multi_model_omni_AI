from __future__ import annotations

import ast
import operator
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from app.tools.base import Tool, ToolContext

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float | int:
    """Arithmetic only (no names, calls, attributes): never uses eval()."""
    if len(expr) > 200:
        raise ValueError("Expression too long.")

    def ev(n: ast.AST):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("Exponent too large.")
            return _OPS[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("Only basic arithmetic is allowed.")

    return ev(ast.parse(expr.strip(), mode="eval").body)


class CalcArgs(BaseModel):
    expression: str = Field(..., description="Arithmetic expression, e.g. '(12.5 * 3) / 4'")


class TimeArgs(BaseModel):
    timezone: str = Field("UTC", description="IANA timezone, e.g. 'Asia/Kolkata'")


class EmptyArgs(BaseModel):
    pass


class DeleteDocArgs(BaseModel):
    document_id: str = Field(..., min_length=8, max_length=64, description="Id from list_documents")


class GenerateImageArgs(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=2000, description="Exact, complete description of the image to create, preserving every requested subject and detail.")
    style: str = Field("cinematic", description="One of: cinematic, photorealistic, vivid, digital-art, minimal, 3d-render, anime")
    aspect: str = Field("landscape", description="One of: landscape, square, portrait")
    quality: str = Field("4k", description="One of: 4k, hd, standard")
    prompt_mode: str = Field("exact", description="One of: exact (strictly preserves user prompt, no unrequested subjects), balanced (adds subtle lighting/composition), creative (richer environment)")
    verify_accuracy: bool = Field(True, description="Run vision QA check against the prompt and auto-retry with a fixed prompt if score is low.")
    rich_scene: bool = Field(False, description="Only for short prompts when extra environmental storytelling is explicitly desired.")


class GenerateAudioArgs(BaseModel):
    prompt: str = Field(..., min_length=2, max_length=2500, description="What to speak or write a spoken script about.")
    mode: str = Field("script", description="'script' to write a spoken script first, or 'direct' to read text verbatim.")


class GenerateVideoArgs(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=1500, description="Topic or storyboard description for the video.")
    scene_count: int = Field(4, ge=2, le=6, description="Number of storyboard scenes (2-6).")


class GenerateDocArgs(BaseModel):
    prompt: str = Field(..., min_length=3, max_length=3000, description="Instructions for the document to generate.")
    doc_type: str = Field("report", description="One of: report, proposal, guide, summary, faq, readme")
    title: str = Field("", max_length=120, description="Optional document title.")


async def _calc(ctx: ToolContext, a: dict) -> str:
    return str(safe_eval(a["expression"]))


async def _time(ctx: ToolContext, a: dict) -> str:
    try:
        tz = ZoneInfo(a["timezone"])
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"Unknown timezone '{a['timezone']}'")
    return datetime.now(tz).isoformat(timespec="seconds")


async def _list_docs(ctx: ToolContext, a: dict) -> str:
    docs = await ctx.services.documents.list(ctx.owner_id)
    if not docs:
        return "No documents uploaded."
    return "\n".join(f"{d['id']}: {d['filename']} ({d['pages']} pages, {d['chunks']} chunks)" for d in docs)


async def _delete_doc(ctx: ToolContext, a: dict) -> str:
    ok = await ctx.services.documents.delete(ctx.owner_id, a["document_id"])
    return "Document deleted." if ok else "Document not found."


async def _gen_image(ctx: ToolContext, a: dict) -> str:
    import json
    valid_styles = ("cinematic", "photorealistic", "vivid", "digital-art", "minimal", "3d-render", "anime")
    style = a.get("style", "cinematic")
    if style not in valid_styles:
        style = "cinematic"
    aspect = a.get("aspect", "landscape")
    if aspect not in ("square", "landscape", "portrait"):
        aspect = "landscape"
    quality = a.get("quality", "4k")
    if quality not in ("standard", "hd", "4k"):
        quality = "4k"
    prompt_mode = a.get("prompt_mode", "exact")
    if prompt_mode not in ("exact", "balanced", "creative"):
        prompt_mode = "exact"
    verify_accuracy = bool(a.get("verify_accuracy", True))
    res = await ctx.services.genai.generate_image(
        ctx.owner_id, a["prompt"], style=style, aspect=aspect,
        quality=quality, rich_scene=bool(a.get("rich_scene", False)),
        prompt_mode=prompt_mode, verify_accuracy=verify_accuracy,
    )
    return json.dumps({
        "generated_kind": "image", "upload_id": res["upload_id"], "filename": res["filename"],
        "provider": res["provider"], "model": res.get("model", ""), "quality": res["quality"],
        "prompt_mode": res.get("prompt_mode", prompt_mode),
        "width": res["width"], "height": res["height"],
        "native_width": res.get("native_width"), "native_height": res.get("native_height"),
        "attempts": res.get("attempts", 1),
        "accuracy_score": res.get("accuracy_score"),
        "accuracy_feedback": res.get("accuracy_feedback", ""),
        "missing_elements": res.get("missing_elements", []),
        "prompt": res["prompt"], "note": res.get("note", ""),
    })


async def _gen_audio(ctx: ToolContext, a: dict) -> str:
    import json
    mode = "direct" if a.get("mode") == "direct" else "script"
    res = await ctx.services.genai.generate_audio(ctx.owner_id, a["prompt"], mode=mode)
    return json.dumps({"generated_kind": "audio", "upload_id": res["upload_id"], "filename": res["filename"],
                       "script": res["script"][:300]})


async def _gen_video(ctx: ToolContext, a: dict) -> str:
    import json
    res = await ctx.services.genai.generate_video(ctx.owner_id, a["prompt"], scene_count=int(a.get("scene_count", 4)))
    return json.dumps({"generated_kind": "video", "upload_id": res["upload_id"], "filename": res["filename"],
                       "duration_s": res["duration_s"], "scenes": len(res["scenes"])})


async def _gen_doc(ctx: ToolContext, a: dict) -> str:
    import json
    res = await ctx.services.genai.generate_document(
        ctx.owner_id, a["prompt"], doc_type=a.get("doc_type", "report"),
        title=a.get("title") or None, documents=ctx.services.documents,
    )
    return json.dumps({"generated_kind": "document", "upload_id": res["upload_id"], "filename": res["filename"],
                       "title": res["title"], "document_id": res.get("document_id")})


def builtin_tools() -> list[Tool]:
    return [
        Tool("calculator", "Evaluate a basic arithmetic expression exactly.", _calc, CalcArgs),
        Tool("get_current_time", "Get the current date and time in a timezone.", _time, TimeArgs),
        Tool("list_documents", "List the user's uploaded documents with ids.", _list_docs, EmptyArgs),
        Tool("delete_document", "Permanently delete one of the user's uploaded documents. Sensitive: needs human approval.",
             _delete_doc, DeleteDocArgs, sensitive=True),
        Tool("generate_image", "Create/generate a new image from a text prompt when the user asks to create, draw, or generate an image.",
             _gen_image, GenerateImageArgs),
        Tool("generate_audio", "Create/generate spoken audio (MP3) from a prompt or script when the user asks to generate audio or speech.",
             _gen_audio, GenerateAudioArgs),
        Tool("generate_video", "Create/generate a short storyboard MP4 video from a prompt when the user asks to make or generate a video.",
             _gen_video, GenerateVideoArgs),
        Tool("generate_document", "Create/generate a structured DOCX document (report, proposal, guide, README, FAQ) and index it in ChromaDB.",
             _gen_doc, GenerateDocArgs),
    ]
