"""Generative AI service across all four modalities:
  - Image:    fidelity-first prompt builder -> OpenAI / OpenAI-compatible / HuggingFace / Pollinations
              -> optional vision-model accuracy verification & auto-retry -> clean mastering
  - Audio:    script writer (optional LLM) -> Edge TTS speech synthesis
  - Video:    storyboard script (LLM) -> rendered multi-scene MP4 clip via OpenCV + Pillow
  - Document: structured content generation (LLM) -> DOCX (+ optional ChromaDB indexing)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import math
import re
import textwrap
import urllib.parse
from io import BytesIO

import cv2
import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from app.config import Settings
from app.services.audio_service import TTSService
from app.services.image_service import to_data_url, vision_content
from app.services.llm_service import LLMRuntime, extract_json, text_of
from app.services.upload_service import UploadService

logger = logging.getLogger(__name__)

# Concise, high-signal style anchors so the user's actual subject stays dominant in token budget.
STYLE_PRESETS = {
    "cinematic": (
        "cinematic golden-hour wildlife/editorial photography, natural atmospheric depth, "
        "dramatic rim lighting, crisp subject detail, 35mm filmic color grading"
    ),
    "photorealistic": (
        "photorealistic 35mm DSLR photograph, natural lighting, authentic textures, "
        "accurate anatomy and proportions, crisp focus, true-to-life colors"
    ),
    "vivid": (
        "vivid high-detail visual, rich balanced lighting, crisp focal subject, "
        "dynamic composition, strong depth and color harmony"
    ),
    "digital-art": (
        "detailed digital concept art illustration, painterly atmosphere, dramatic lighting, "
        "cohesive storytelling composition, rich color grading"
    ),
    "3d-render": (
        "detailed 3D cinema render, path-traced global illumination, physically based materials, "
        "realistic reflections and depth of field"
    ),
    "anime": (
        "feature-film anime illustration, crisp expressive linework, luminous atmospheric lighting, "
        "detailed painted backgrounds, vibrant palette"
    ),
    "minimal": (
        "minimalist editorial photograph, clean composition, deliberate negative space, "
        "soft directional lighting, refined textures"
    ),
}

# Exact-ratio native generation sizes (matches MASTER_SIZES 16:9 / 1:1 / 9:16 so zero cropping occurs)
PROVIDER_SIZES = {
    "square": (1024, 1024),
    "landscape": (1024, 576),
    "portrait": (576, 1024),
}

# OpenAI gpt-image-* native sizes
OPENAI_PROVIDER_SIZES = {
    "square": (1024, 1024),
    "landscape": (1536, 1024),
    "portrait": (1024, 1536),
}

# Legacy public Pollinations free-tier safe sizes (<=768–1024px)
POLLINATIONS_PUBLIC_SIZES = {
    "square": (768, 768),
    "landscape": (1024, 576),
    "portrait": (576, 1024),
}

# Final mastered output dimensions per quality tier
MASTER_SIZES = {
    "standard": {
        "square": (1024, 1024),
        "landscape": (1280, 720),
        "portrait": (720, 1280),
    },
    "hd": {
        "square": (1536, 1536),
        "landscape": (1920, 1080),
        "portrait": (1080, 1920),
    },
    "4k": {
        "square": (2880, 2880),
        "landscape": (3840, 2160),
        "portrait": (2160, 3840),
    },
}

ASPECT_SIZES = MASTER_SIZES["4k"]

NEGATIVE_GUIDANCE = (
    "blurry, low resolution, deformed anatomy, deformed face, extra limbs, fused body parts, "
    "wrong subject, missing requested objects, plastic skin, watermark, signature, logo, text overlay"
)

VALID_PROMPT_MODES = ("exact", "balanced", "creative")


def _smart_truncate(text: str, max_chars: int) -> str:
    """Truncate text cleanly at a sentence or word boundary — never mid-word."""
    clean = " ".join((text or "").split())
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars]
    for sep in (". ", "; ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= int(max_chars * 0.6):
            return cut[:idx].rstrip(" ,;:")
    return cut.rstrip()


def _dedupe_models(models: list[str]) -> list[str]:
    return [m for m in dict.fromkeys(m.strip() for m in models if m and m.strip())]


def configured_image_providers(settings: Settings) -> list[str]:
    """Return available image provider identifiers (never exposes API keys)."""
    available: list[str] = []
    if settings.openai_api_key:
        available.append("openai")
    if settings.image_api_base and settings.image_api_key:
        available.append("openai_compatible")
    if settings.hf_token:
        available.append("huggingface")
    if settings.pollinations_api_key:
        available.append("pollinations_auth")
    available.append("pollinations_public")
    return available


def _master_image(img_bytes: bytes, target_size: tuple[int, int], quality: str) -> tuple[bytes, int, int, int, int]:
    """Studio mastering pass preserving aspect ratio and reporting native vs output dimensions."""
    img = Image.open(BytesIO(img_bytes)).convert("RGB")
    nw, nh = img.size
    tw, th = target_size
    if img.size != (tw, th):
        sw, sh = img.size
        target_ratio = tw / max(1, th)
        src_ratio = sw / max(1, sh)
        if abs(src_ratio - target_ratio) > 0.01:
            if src_ratio > target_ratio:
                new_w = int(sh * target_ratio)
                left = (sw - new_w) // 2
                img = img.crop((left, 0, left + new_w, sh))
            else:
                new_h = int(sw / target_ratio)
                top = (sh - new_h) // 2
                img = img.crop((0, top, sw, top + new_h))
        img = img.resize((tw, th), Image.Resampling.LANCZOS)

    if quality in ("hd", "4k"):
        # Gentle unsharp mask brings out fine texture without ringing/halos on soft generations
        img = img.filter(ImageFilter.UnsharpMask(
            radius=1.1 if quality == "4k" else 0.9,
            percent=75 if quality == "4k" else 65,
            threshold=4,
        ))
        img = ImageEnhance.Contrast(img).enhance(1.04)
        img = ImageEnhance.Color(img).enhance(1.04)

    out = BytesIO()
    img.save(out, format="PNG", optimize=False)
    return out.getvalue(), img.size[0], img.size[1], nw, nh


def _load_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _palette_from_prompt(prompt: str) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    h = hashlib.sha256(prompt.encode("utf-8")).digest()
    p1 = (30 + h[0] % 90, 40 + h[1] % 90, 110 + h[2] % 120)
    p2 = (80 + h[3] % 110, 40 + h[4] % 90, 120 + h[5] % 115)
    accent = (120 + h[6] % 120, 160 + h[7] % 85, 200 + h[8] % 55)
    return p1, p2, accent


def _render_art_poster(prompt: str, size: tuple[int, int], subtitle: str = "OmniAI Visual Preview") -> bytes:
    """Deterministic procedural gradient + geometric artwork fallback (offline / mock mode)."""
    w, h = size
    c1, c2, acc = _palette_from_prompt(prompt)
    yy, xx = np.mgrid[0:h, 0:w]
    t = (xx / max(1, w) * 0.6 + yy / max(1, h) * 0.4).clip(0, 1)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for ch in range(3):
        arr[:, :, ch] = (c1[ch] * (1 - t) + c2[ch] * t).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    # Soft layered geometric orbs for a sleek studio-art look
    digest = hashlib.blake2b(prompt.encode("utf-8"), digest_size=16).digest()
    for i in range(4):
        cx = int(w * (0.18 + ((digest[i * 2] / 255.0) * 0.64)))
        cy = int(h * (0.18 + ((digest[i * 2 + 1] / 255.0) * 0.52)))
        r = int(min(w, h) * (0.14 + (i * 0.06)))
        alpha = 42 - i * 6
        od.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*acc, alpha))

    img = Image.alpha_composite(img, overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Crisp bottom glass panel with prompt caption
    panel_h = max(120, int(h * 0.25))
    panel = Image.new("RGBA", (w, panel_h), (8, 12, 24, 175))
    img.paste(panel, (0, h - panel_h), panel)
    draw = ImageDraw.Draw(img)
    pad = max(24, w // 24)
    title_font = _load_font(max(18, w // 36), bold=True)
    body_font = _load_font(max(14, w // 44), bold=False)
    draw.text((pad, h - panel_h + 18), subtitle.upper(), font=title_font, fill=acc)
    wrapped = textwrap.wrap(prompt.strip(), width=max(26, w // 16))[:3]
    y = h - panel_h + 52
    for line in wrapped:
        draw.text((pad, y), line, font=body_font, fill=(240, 244, 255))
        y += int(max(20, w // 32))

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _render_scene_frame(
    title: str,
    caption: str,
    scene_idx: int,
    total_scenes: int,
    size: tuple[int, int],
    progress: float,
) -> np.ndarray:
    """Render one animated BGR frame for OpenCV VideoWriter."""
    w, h = size
    c1, c2, acc = _palette_from_prompt(f"{title}-{scene_idx}")
    yy, xx = np.mgrid[0:h, 0:w]
    shift = math.sin(progress * math.pi) * 0.2
    t = (xx / max(1, w) * (0.55 + shift) + yy / max(1, h) * (0.45 - shift)).clip(0, 1)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for ch in range(3):
        arr[:, :, ch] = (c1[ch] * (1 - t) + c2[ch] * t).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    orb_x = int(w * (0.2 + 0.6 * progress))
    orb_y = int(h * 0.35 + math.sin(progress * math.pi * 2) * 28)
    r = int(min(w, h) * 0.28)
    od.ellipse((orb_x - r, orb_y - r, orb_x + r, orb_y + r), fill=(*acc, 55))
    img = Image.alpha_composite(img, overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    pad = 48
    kicker_font = _load_font(18, bold=True)
    head_font = _load_font(34, bold=True)
    cap_font = _load_font(22, bold=False)

    draw.text((pad, pad), f"SCENE {scene_idx + 1} / {total_scenes}", font=kicker_font, fill=acc)
    y = pad + 56
    for line in textwrap.wrap(title, width=34)[:2]:
        draw.text((pad, y), line, font=head_font, fill=(255, 255, 255))
        y += 44
    y += 18
    for line in textwrap.wrap(caption, width=48)[:4]:
        draw.text((pad, y), line, font=cap_font, fill=(226, 232, 240))
        y += 32

    # Smooth progress bar along the bottom
    bar_y = h - 18
    draw.rectangle((pad, bar_y, w - pad, bar_y + 5), fill=(255, 255, 255, 60))
    fill_x = int(pad + (w - 2 * pad) * ((scene_idx + progress) / max(1, total_scenes)))
    draw.rectangle((pad, bar_y, fill_x, bar_y + 5), fill=acc)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _encode_storyboard_mp4(scenes: list[dict], size: tuple[int, int] = (960, 540), fps: int = 12, secs_per_scene: float = 2.5) -> bytes:
    """Write scenes into a temporary MP4 file and return raw bytes."""
    import os
    import tempfile

    w, h = size
    frames_per_scene = max(6, int(fps * secs_per_scene))
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("Could not initialize video writer.")
        try:
            for idx, sc in enumerate(scenes):
                title = str(sc.get("title") or f"Scene {idx + 1}")
                caption = str(sc.get("narration") or sc.get("visual") or "")
                for f in range(frames_per_scene):
                    prog = f / max(1, frames_per_scene - 1)
                    writer.write(_render_scene_frame(title, caption, idx, len(scenes), size, prog))
        finally:
            writer.release()
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        if os.path.exists(path):
            os.unlink(path)


def _build_docx_bytes(title: str, markdown_body: str) -> bytes:
    import docx

    d = docx.Document()
    d.add_heading(title, level=0)
    for raw_line in markdown_body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("### "):
            d.add_heading(line[4:].strip(), level=3)
        elif line.startswith("## "):
            d.add_heading(line[3:].strip(), level=2)
        elif line.startswith("# "):
            d.add_heading(line[2:].strip(), level=1)
        elif line.startswith(("- ", "* ")):
            d.add_paragraph(line[2:].strip(), style="List Bullet")
        else:
            d.add_paragraph(line)
    buf = BytesIO()
    d.save(buf)
    return buf.getvalue()


class GenAIService:
    """Unified Generative AI creation engine for images, audio, video, and documents."""

    def __init__(self, runtime: LLMRuntime, uploads: UploadService, tts: TTSService, settings: Settings):
        self.runtime = runtime
        self.uploads = uploads
        self.tts = tts
        self.s = settings

    # -- prompt helper ------------------------------------------------------------------
    async def _enhance_image_prompt(
        self,
        instruction: str,
        style: str,
        *,
        prompt_mode: str = "exact",
        rich_scene: bool = False,
        feedback: str | None = None,
    ) -> str:
        clean = " ".join(instruction.strip().split())
        style_desc = STYLE_PRESETS.get(style, STYLE_PRESETS["cinematic"])
        word_count = len(clean.split())

        if self.s.llm_provider == "mock":
            richness = (
                "Richly populated multi-layered scene with vivid foreground, midground and background details, "
                "dynamic natural motion, dramatic lighting, sharp focal subject."
                if rich_scene else ""
            )
            return " ".join(p for p in (f"{clean}.", richness, style_desc) if p).strip()

        # In "exact" mode, when the user already wrote a detailed prompt and this is the first attempt,
        # DO NOT inflate or rewrite it — preserve every literal detail and just add the concise style tag.
        if prompt_mode == "exact" and word_count >= 20 and not feedback:
            return _smart_truncate(f"{clean}, {style_desc}", 900)

        if prompt_mode == "creative" or (rich_scene and prompt_mode != "exact"):
            fidelity_rule = (
                "Keep EVERY subject and action requested by the user as the unmistakable focal center, "
                "and enrich the environment with realistic foreground framing, atmospheric depth, and lighting. "
                "Aim for 75-110 words."
            )
        elif prompt_mode == "balanced":
            fidelity_rule = (
                "Preserve EVERY requested subject, count, action, setting, and mood accurately. "
                "Do NOT invent unrelated main subjects or people. Add only concrete lighting, composition, "
                "and texture details. Aim for 55-85 words."
            )
        else:  # exact
            fidelity_rule = (
                "STRICT FIDELITY: Include EVERY subject, object, animal, setting, color, pose, and action "
                "the user asked for — put the primary subject and setting in the VERY FIRST sentence. "
                "Do NOT add unrequested people, characters, animals, or unrelated objects. "
                "Avoid camera-spec fluff and negative wording ('no', 'zero'). Aim for 40-75 words."
            )

        retry_note = f"\nPrevious image attempt failed accuracy check. FIX THESE EXACT ISSUES: {feedback}" if feedback else ""
        try:
            reply = await self.runtime.answer.ainvoke([
                SystemMessage(
                    content=(
                        "You are a precision prompt engineer for modern diffusion/Flux/GPT-Image models. "
                        f"Rewrite the user's request into a single crisp visual prompt. {fidelity_rule} "
                        "Use concrete, visible nouns and spatial layout (foreground/center/background). "
                        "Output ONLY the prompt text — no quotes, headings, bullet points, or commentary."
                    )
                ),
                HumanMessage(
                    content=(
                        f"User prompt: {clean}\n"
                        f"Target style ({style}): {style_desc}{retry_note}"
                    )
                ),
            ])
            enhanced = text_of(reply.content).strip().strip('"').strip("'")
            enhanced = re.sub(r"\s+", " ", enhanced)
            return _smart_truncate(enhanced, 900) if enhanced else f"{clean}, {style_desc}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Prompt enhancement skipped (%s)", exc)
            return _smart_truncate(f"{clean}, {style_desc}", 900)

    # -- vision accuracy verifier -------------------------------------------------------
    async def _verify_image_accuracy(self, user_prompt: str, img_bytes: bytes, style: str) -> dict | None:
        """Use the configured vision model to score prompt adherence and detect missing/wrong elements."""
        if self.s.llm_provider == "mock":
            return None
        try:
            data_url = await asyncio.to_thread(to_data_url, img_bytes)
            reply = await self.runtime.vision.ainvoke([
                SystemMessage(
                    content=(
                        "You are a strict image-generation QA evaluator. Compare the generated image against "
                        "the user's requested prompt. Score accuracy 1-10 (10 = every key subject, setting, "
                        "action, and composition matches clearly with sharp anatomy/quality; <=5 = wrong subject, "
                        "missing core elements, severe deformities, or blurry/mushy result). "
                        'Return ONLY valid JSON: {"score": <int 1-10>, "feedback": "<1 crisp sentence>", '
                        '"missing_elements": ["..."], "fix_prompt": "<concise corrected image prompt '
                        '45-75 words that explicitly fixes every missing/wrong element and keeps the exact user intent>"}'
                    )
                ),
                HumanMessage(
                    content=vision_content(
                        f"User requested prompt: {user_prompt}\nRequested style: {style}",
                        [data_url],
                    )
                ),
            ])
            parsed = extract_json(text_of(reply.content))
            score = max(1, min(10, int(parsed.get("score", 5))))
            missing = [str(m).strip() for m in (parsed.get("missing_elements") or []) if str(m).strip()][:6]
            return {
                "score": score,
                "feedback": str(parsed.get("feedback") or "").strip(),
                "missing_elements": missing,
                "fix_prompt": str(parsed.get("fix_prompt") or "").strip(),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Vision accuracy check skipped (%s)", exc)
            return None

    # -- provider dispatch --------------------------------------------------------------
    async def _call_image_providers(
        self,
        prompt_text: str,
        *,
        aspect: str,
        quality: str,
        seed: int,
    ) -> tuple[bytes | None, str, str, list[str]]:
        """Try configured image providers in quality order and return (bytes, provider, model, errors)."""
        import httpx

        mode = self.s.image_gen_provider
        errors: list[str] = []

        # 1) OpenAI Images API (highest prompt adherence & typography)
        if mode in ("auto", "openai") and self.s.openai_api_key:
            oa_w, oa_h = OPENAI_PROVIDER_SIZES[aspect]
            oa_quality = "high" if quality in ("hd", "4k") else "medium"
            for oa_model in _dedupe_models([self.s.openai_image_model, "gpt-image-1"]):
                try:
                    async with httpx.AsyncClient(timeout=self.s.image_gen_timeout_s) as client:
                        resp = await client.post(
                            "https://api.openai.com/v1/images/generations",
                            headers={"Authorization": f"Bearer {self.s.openai_api_key.get_secret_value()}"},
                            json={
                                "model": oa_model,
                                "prompt": _smart_truncate(prompt_text, 3500),
                                "size": f"{oa_w}x{oa_h}",
                                "quality": oa_quality,
                            },
                        )
                        if resp.status_code == 200:
                            item = resp.json()["data"][0]
                            img_bytes = (
                                base64.b64decode(item["b64_json"])
                                if item.get("b64_json")
                                else (await client.get(item["url"])).content
                            )
                            if img_bytes and len(img_bytes) > 4000:
                                return img_bytes, "openai", f"{oa_model} ({oa_quality})", errors
                        msg = f"openai({oa_model}) HTTP {resp.status_code}"
                        errors.append(msg)
                        logger.warning("%s: %s", msg, resp.text[:200])
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"openai({oa_model}) {type(exc).__name__}")
                    logger.warning("OpenAI image gen failed (%s)", exc)

        # 2) OpenAI-compatible Images API (Together AI, fal, Fireworks, local SD server, etc.)
        if mode in ("auto", "openai_compatible") and self.s.image_api_base and self.s.image_api_key:
            base = self.s.image_api_base.rstrip("/")
            pw, ph = PROVIDER_SIZES[aspect]
            compat_model = self.s.image_api_model or "black-forest-labs/FLUX.1-dev"
            try:
                async with httpx.AsyncClient(timeout=self.s.image_gen_timeout_s) as client:
                    payload = {
                        "model": compat_model,
                        "prompt": _smart_truncate(prompt_text, 2000),
                        "width": pw,
                        "height": ph,
                        "seed": seed,
                        "response_format": "b64_json",
                    }
                    resp = await client.post(
                        f"{base}/images/generations",
                        headers={"Authorization": f"Bearer {self.s.image_api_key.get_secret_value()}"},
                        json=payload,
                    )
                    if resp.status_code == 200:
                        item = resp.json()["data"][0]
                        img_bytes = (
                            base64.b64decode(item["b64_json"])
                            if item.get("b64_json")
                            else (await client.get(item["url"])).content
                        )
                        if img_bytes and len(img_bytes) > 4000:
                            return img_bytes, "openai_compatible", compat_model, errors
                    errors.append(f"openai_compatible HTTP {resp.status_code}")
                    logger.warning("openai_compatible HTTP %s: %s", resp.status_code, resp.text[:200])
            except Exception as exc:  # noqa: BLE001
                errors.append(f"openai_compatible {type(exc).__name__}")
                logger.warning("openai_compatible image gen failed (%s)", exc)

        # 3) Hugging Face Inference Router (free credits available, real FLUX.1-schnell / FLUX.1-dev)
        if mode in ("auto", "huggingface") and self.s.hf_token:
            pw, ph = PROVIDER_SIZES[aspect]
            hf_models = _dedupe_models([
                self.s.hf_image_model,
                "black-forest-labs/FLUX.1-schnell",
            ])
            for hf_model in hf_models:
                try:
                    url = f"https://router.huggingface.co/hf-inference/models/{hf_model}"
                    async with httpx.AsyncClient(timeout=self.s.image_gen_timeout_s) as client:
                        resp = await client.post(
                            url,
                            headers={"Authorization": f"Bearer {self.s.hf_token.get_secret_value()}"},
                            json={
                                "inputs": _smart_truncate(prompt_text, 1000),
                                "parameters": {
                                    "width": pw,
                                    "height": ph,
                                    "seed": seed,
                                    "negative_prompt": NEGATIVE_GUIDANCE,
                                },
                            },
                        )
                        ctype = resp.headers.get("content-type", "")
                        if resp.status_code == 200 and ctype.startswith("image/") and len(resp.content) > 4000:
                            return resp.content, "huggingface", hf_model, errors
                        errors.append(f"hf({hf_model}) HTTP {resp.status_code}")
                        logger.warning("HuggingFace(%s) HTTP %s ctype=%s", hf_model, resp.status_code, ctype)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"hf({hf_model}) {type(exc).__name__}")
                    logger.warning("HuggingFace(%s) failed: %s", hf_model, exc)

        # 4) Pollinations authenticated API (gen.pollinations.ai — modern Flux.2 / Flux.1 / z-image-turbo)
        if mode in ("auto", "pollinations") and self.s.pollinations_api_key:
            pw, ph = PROVIDER_SIZES[aspect]
            encoded = urllib.parse.quote(_smart_truncate(prompt_text, 900), safe="")
            poll_models = _dedupe_models([
                self.s.pollinations_model,
                "black-forest-labs/flux.1-schnell",
                "tongyi-mai/z-image-turbo",
                "flux",
            ])
            headers = {"Authorization": f"Bearer {self.s.pollinations_api_key.get_secret_value()}"}
            for cand in poll_models:
                try:
                    url = (
                        f"https://gen.pollinations.ai/image/{encoded}"
                        f"?model={urllib.parse.quote(cand, safe='')}&width={pw}&height={ph}"
                        f"&seed={seed}&enhance=false&nologo=true"
                    )
                    async with httpx.AsyncClient(timeout=self.s.image_gen_timeout_s, follow_redirects=True) as client:
                        resp = await client.get(url, headers=headers)
                        ctype = resp.headers.get("content-type", "")
                        if resp.status_code == 200 and ctype.startswith("image/") and len(resp.content) > 4000:
                            return resp.content, "pollinations", cand, errors
                        errors.append(f"pollinations_auth({cand}) HTTP {resp.status_code}")
                        logger.warning("PollinationsAuth(%s) status=%s ctype=%s", cand, resp.status_code, ctype)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"pollinations_auth({cand}) {type(exc).__name__}")
                    logger.warning("PollinationsAuth(%s) failed: %s", cand, exc)

        # 5) Pollinations public free endpoint (no key) — enhance=false to prevent double-rewriting drift,
        #    active model names only (flux-realism is deprecated!), word-boundary URL cap <= 480 chars.
        if mode in ("auto", "pollinations"):
            pw, ph = POLLINATIONS_PUBLIC_SIZES[aspect]
            concise = _smart_truncate(prompt_text, 480)
            encoded = urllib.parse.quote(concise, safe="")
            preferred = (self.s.pollinations_model or "flux").strip()
            # Map deprecated style aliases to active models
            if preferred in ("flux-realism", "flux-anime", "flux-3d"):
                preferred = "flux"
            pub_models = _dedupe_models([preferred, "flux", "turbo"])
            for cand in pub_models:
                try:
                    url = (
                        f"https://image.pollinations.ai/prompt/{encoded}"
                        f"?width={pw}&height={ph}&seed={seed}"
                        f"&model={urllib.parse.quote(cand, safe='')}&enhance=false&nologo=true"
                    )
                    async with httpx.AsyncClient(timeout=self.s.image_gen_timeout_s, follow_redirects=True) as client:
                        resp = await client.get(url)
                        ctype = resp.headers.get("content-type", "")
                        if resp.status_code == 200 and ctype.startswith("image/") and len(resp.content) > 4000:
                            return resp.content, "pollinations", f"{cand} (public)", errors
                        errors.append(f"pollinations({cand}) HTTP {resp.status_code}")
                        logger.warning("Pollinations(%s) status=%s ctype=%s", cand, resp.status_code, ctype)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"pollinations({cand}) {type(exc).__name__}")
                    logger.warning("Pollinations(%s) failed: %s", cand, exc)

        return None, "local_preview", "procedural-canvas", errors

    # -- 1. Image Generation ------------------------------------------------------------
    async def generate_image(
        self,
        owner: str,
        prompt: str,
        *,
        style: str = "cinematic",
        aspect: str = "landscape",
        quality: str | None = None,
        rich_scene: bool = False,
        prompt_mode: str | None = None,
        verify_accuracy: bool | None = None,
        seed: int | None = None,
    ) -> dict:
        quality = quality or self.s.image_gen_quality
        if quality not in MASTER_SIZES:
            quality = "4k"
        aspect = aspect if aspect in PROVIDER_SIZES else "landscape"
        prompt_mode = prompt_mode or self.s.image_prompt_mode
        if prompt_mode not in VALID_PROMPT_MODES:
            prompt_mode = "exact"
        should_verify = self.s.image_verify_accuracy if verify_accuracy is None else bool(verify_accuracy)
        target_size = MASTER_SIZES[quality][aspect]
        base_seed = (
            int(seed)
            if seed is not None
            else int.from_bytes(hashlib.blake2b(prompt.encode("utf-8"), digest_size=4).digest(), "big") % 1_000_000
        )

        enhanced = await self._enhance_image_prompt(
            prompt, style, prompt_mode=prompt_mode, rich_scene=rich_scene
        )
        mode = self.s.image_gen_provider
        note = ""
        accuracy_score: int | None = None
        accuracy_feedback = ""
        missing_elements: list[str] = []
        attempts_run = 0

        if self.s.llm_provider == "mock" or mode == "local":
            img_bytes = await asyncio.to_thread(_render_art_poster, prompt, PROVIDER_SIZES[aspect], "OmniAI 4K Preview")
            provider_used, model_used = "local_preview", "procedural-canvas"
            attempts_run = 1
            note = (
                "Generated locally as a styled preview (mock/local mode). "
                "Configure OMNI_OPENAI_API_KEY, OMNI_HF_TOKEN, or OMNI_POLLINATIONS_API_KEY for accurate AI renders."
            )
        else:
            max_attempts = self.s.image_max_attempts if should_verify else 1
            min_score = self.s.image_min_accuracy_score
            best_bytes: bytes | None = None
            best_score = -1
            best_provider = "local_preview"
            best_model = "procedural-canvas"
            best_prompt = enhanced
            best_seed = base_seed
            best_feedback = ""
            best_missing: list[str] = []
            last_errors: list[str] = []
            current_prompt = enhanced

            for attempt in range(max_attempts):
                attempts_run = attempt + 1
                cur_seed = base_seed if attempt == 0 else (base_seed + attempt * 7919) % 1_000_000
                cand_bytes, cand_provider, cand_model, errs = await self._call_image_providers(
                    current_prompt, aspect=aspect, quality=quality, seed=cur_seed
                )
                last_errors = errs
                if cand_bytes is None:
                    if best_bytes is None and attempt == max_attempts - 1:
                        break
                    continue

                if should_verify:
                    check = await self._verify_image_accuracy(prompt, cand_bytes, style)
                    if check is not None:
                        score = check["score"]
                        if score > best_score:
                            best_bytes = cand_bytes
                            best_score = score
                            best_provider = cand_provider
                            best_model = cand_model
                            best_prompt = current_prompt
                            best_seed = cur_seed
                            best_feedback = check["feedback"]
                            best_missing = check["missing_elements"]
                        if score >= min_score:
                            break
                        if attempt + 1 < max_attempts:
                            fix = check.get("fix_prompt") or ""
                            if fix:
                                current_prompt = _smart_truncate(fix, 900)
                            else:
                                fb = check.get("feedback") or ", ".join(check.get("missing_elements") or [])
                                current_prompt = await self._enhance_image_prompt(
                                    prompt, style, prompt_mode="exact", rich_scene=False, feedback=fb
                                )
                            continue
                        break

                # Verification disabled or vision check unavailable: accept first successful image
                best_bytes = cand_bytes
                best_provider = cand_provider
                best_model = cand_model
                best_prompt = current_prompt
                best_seed = cur_seed
                break

            if best_bytes is None:
                img_bytes = await asyncio.to_thread(
                    _render_art_poster, prompt, PROVIDER_SIZES[aspect], "Provider Unavailable · Configure API Key"
                )
                provider_used, model_used = "local_preview", "procedural-canvas"
                err_hint = f" ({'; '.join(last_errors[:3])})" if last_errors else ""
                note = (
                    f"Remote image providers failed or rate-limited{err_hint}, so a local placeholder was rendered. "
                    "Add OMNI_OPENAI_API_KEY, OMNI_HF_TOKEN, or OMNI_POLLINATIONS_API_KEY in backend/.env for accurate results."
                )
            else:
                img_bytes = best_bytes
                provider_used = best_provider
                model_used = best_model
                enhanced = best_prompt
                base_seed = best_seed
                if best_score >= 0:
                    accuracy_score = best_score
                    accuracy_feedback = best_feedback
                    missing_elements = best_missing
                if provider_used == "pollinations" and "(public)" in model_used:
                    note = (
                        "Using Pollinations free public tier (rate-limited, lower native fidelity). "
                        "Set OMNI_OPENAI_API_KEY (gpt-image-1.5), OMNI_HF_TOKEN (FLUX.1), or "
                        "OMNI_POLLINATIONS_API_KEY (gen.pollinations.ai) for much higher prompt accuracy."
                    )

        # Aspect-matched mastering pass (reports both native & output resolution honestly)
        mastered_bytes, out_w, out_h, native_w, native_h = await asyncio.to_thread(
            _master_image, img_bytes, target_size, quality
        )
        fname = "generated_image_4k.png" if quality == "4k" else "generated_image.png"
        meta = await self.uploads.save(owner, fname, mastered_bytes, source="generated")
        return {
            "upload_id": meta["id"],
            "filename": meta["filename"],
            "mime": meta["mime"],
            "prompt": prompt,
            "enhanced_prompt": enhanced,
            "negative_guidance": NEGATIVE_GUIDANCE,
            "style": style,
            "aspect": aspect,
            "quality": quality,
            "prompt_mode": prompt_mode,
            "rich_scene": rich_scene,
            "width": out_w,
            "height": out_h,
            "native_width": native_w,
            "native_height": native_h,
            "seed": base_seed,
            "attempts": attempts_run,
            "accuracy_score": accuracy_score,
            "accuracy_feedback": accuracy_feedback,
            "missing_elements": missing_elements,
            "provider": provider_used,
            "model": model_used,
            "note": note,
        }

    # -- 2. Audio Generation ------------------------------------------------------------
    async def generate_audio(
        self,
        owner: str,
        instruction: str,
        *,
        mode: str = "script",  # script (write with AI then speak) | direct (speak exact text)
    ) -> dict:
        if mode == "direct" or self.s.llm_provider == "mock":
            script = instruction.strip()
        else:
            reply = await self.runtime.answer.ainvoke([
                SystemMessage(
                    content=(
                        "Write a clear, natural, engaging spoken audio script based on the user's instruction. "
                        "No stage directions, no markdown bullets, just natural spoken sentences (max 220 words)."
                    )
                ),
                HumanMessage(content=instruction),
            ])
            script = text_of(reply.content).strip() or instruction.strip()

        meta = await self.tts.speak_to_upload(owner, script)
        return {
            "upload_id": meta["id"],
            "filename": meta["filename"],
            "mime": meta["mime"],
            "script": script,
            "voice": self.s.tts_voice,
            "provider": self.s.tts_provider,
        }

    # -- 3. Video Generation ------------------------------------------------------------
    async def generate_video(
        self,
        owner: str,
        prompt: str,
        *,
        scene_count: int = 4,
    ) -> dict:
        scene_count = max(2, min(6, scene_count))
        if self.s.llm_provider == "mock":
            scenes = [
                {
                    "title": f"{prompt.strip()[:40]} — Part {i + 1}",
                    "narration": f"Scene {i + 1} explores key visual and narrative details for: {prompt.strip()[:120]}.",
                    "visual": f"Dynamic studio frame #{i + 1} highlighting the theme.",
                }
                for i in range(scene_count)
            ]
        else:
            reply = await self.runtime.answer.ainvoke([
                SystemMessage(
                    content=(
                        f"Create a {scene_count}-scene short video storyboard for the user's prompt. "
                        "Return ONLY valid JSON: "
                        '{"scenes": [{"title": "<short 3-6 words>", "narration": "<1-2 crisp sentences>", "visual": "<visual description>"}]}'
                    )
                ),
                HumanMessage(content=prompt),
            ])
            try:
                parsed = extract_json(text_of(reply.content))
                scenes = [
                    {
                        "title": str(s.get("title") or f"Scene {i + 1}").strip(),
                        "narration": str(s.get("narration") or "").strip(),
                        "visual": str(s.get("visual") or "").strip(),
                    }
                    for i, s in enumerate(parsed.get("scenes") or [])
                ][:scene_count]
            except Exception:  # noqa: BLE001
                scenes = []
            if not scenes:
                scenes = [{"title": prompt[:40], "narration": prompt[:200], "visual": "Clean title frame."}]

        mp4_bytes = await asyncio.to_thread(_encode_storyboard_mp4, scenes)
        meta = await self.uploads.save(owner, "generated_video.mp4", mp4_bytes, source="generated")
        return {
            "upload_id": meta["id"],
            "filename": meta["filename"],
            "mime": meta["mime"],
            "prompt": prompt,
            "scenes": scenes,
            "duration_s": round(len(scenes) * 2.5, 1),
        }

    # -- 4. Document Generation ---------------------------------------------------------
    async def generate_document(
        self,
        owner: str,
        prompt: str,
        *,
        doc_type: str = "report",
        title: str | None = None,
        index_in_chromadb: bool = True,
        documents=None,
    ) -> dict:
        doc_title = (title or prompt.strip().splitlines()[0][:80]).strip() or "Generated Document"
        if self.s.llm_provider == "mock":
            content = (
                f"## Executive Summary\n\nThis {doc_type} was generated by OmniAI for: {prompt.strip()}.\n\n"
                "## Key Points\n\n- Structured headings and clear takeaways\n"
                "- Exported cleanly as a `.docx` file\n- Optionally indexed into ChromaDB for cited Q&A\n"
            )
        else:
            reply = await self.runtime.answer.ainvoke([
                SystemMessage(
                    content=(
                        f"Write a polished, thorough, well-structured {doc_type} in clean Markdown "
                        "with clear section headings (`##`, `###`), bullet points, and actionable insights. "
                        "Do not wrap the whole document in triple backticks."
                    )
                ),
                HumanMessage(content=f"Title: {doc_title}\nInstructions: {prompt}"),
            ])
            content = text_of(reply.content).strip()

        docx_bytes = await asyncio.to_thread(_build_docx_bytes, doc_title, content)
        safe_name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in doc_title)[:48].strip() or "document"
        meta = await self.uploads.save(owner, f"{safe_name}.docx", docx_bytes, source="generated")

        doc_record = None
        if index_in_chromadb and documents is not None:
            try:
                doc_record = await documents.ingest(owner, meta)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Generated doc indexing failed (%s)", exc)

        return {
            "upload_id": meta["id"],
            "filename": meta["filename"],
            "mime": meta["mime"],
            "title": doc_title,
            "doc_type": doc_type,
            "content": content,
            "document_id": doc_record["id"] if doc_record else None,
            "chunks": doc_record["chunks"] if doc_record else 0,
        }
