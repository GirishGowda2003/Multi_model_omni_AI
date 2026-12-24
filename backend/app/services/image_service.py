from __future__ import annotations

import base64
from io import BytesIO

from PIL import Image

MAX_LLM_SIDE = 1568


def to_data_url(data: bytes) -> str:
    """Downscale (token cost control) and encode an already-validated image as a data URL."""
    img = Image.open(BytesIO(data))
    img.thumbnail((MAX_LLM_SIDE, MAX_LLM_SIDE))
    out = BytesIO()
    if img.mode in ("RGBA", "LA", "P"):
        img.convert("RGBA").save(out, "PNG")
        mime = "image/png"
    else:
        img.convert("RGB").save(out, "JPEG", quality=85)
        mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(out.getvalue()).decode()}"


def vision_content(prompt: str, data_urls: list[str]) -> list[dict]:
    return [{"type": "text", "text": prompt},
            *({"type": "image_url", "image_url": {"url": u}} for u in data_urls)]
