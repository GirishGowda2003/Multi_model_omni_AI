from io import BytesIO
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from PIL import Image
from pydantic import SecretStr

from app.main import create_app
from app.services.genai_service import _smart_truncate
from tests.conftest import make_settings, route_json, scripted


def _png_bytes(size=(1024, 576), seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_smart_truncate_respects_word_boundaries():
    s = "A roaring lion walking through a dense green forest with dappled sunlight and tall ferns everywhere"
    out = _smart_truncate(s, 45)
    assert len(out) <= 45
    assert out in s
    assert not out.endswith(" ")
    assert s[len(out)] in (" ", ",", ";", ".")


def test_generate_image_exact_mode_preserves_detailed_prompt_and_retries_on_low_score(tmp_path):
    s = make_settings(tmp_path)
    s.llm_provider = "groq"
    s.groq_api_key = SecretStr("test-key")
    s.pollinations_model = "flux-realism"  # deprecated alias should map away from flux-realism
    s.image_gen_provider = "pollinations"
    s.image_verify_accuracy = True
    s.image_max_attempts = 2
    s.image_min_accuracy_score = 7

    answer_llm = scripted("should not be called for detailed exact prompt on attempt 1")
    vision_llm = scripted(
        '{"score": 4, "feedback": "Missing forest and animals.", "missing_elements": ["forest", "deer"], "fix_prompt": "Adult male lion roaring in a dense sunlit green forest surrounded by fleeing spotted deer and zebras"}',
        '{"score": 9, "feedback": "Lion, dense forest, and fleeing deer are all clearly visible.", "missing_elements": [], "fix_prompt": ""}',
    )
    app = create_app(s, answer_llm=answer_llm, vision_llm=vision_llm, router_llm=scripted(route_json(["text"])))
    captured_urls: list[str] = []

    class FakeResp:
        def __init__(self, body: bytes):
            self.status_code = 200
            self.headers = {"content-type": "image/png"}
            self.content = body
            self.text = ""

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None):
            captured_urls.append(url)
            return FakeResp(_png_bytes((1024, 576), seed=len(captured_urls)))

    with TestClient(app) as c, patch("httpx.AsyncClient", FakeClient):
        long_prompt = (
            "Ultra-realistic cinematic wildlife photograph of a powerful adult male lion walking "
            "through a dense green forest, roaring loudly with spotted deer, zebras, monkeys, "
            "rabbits, and birds fleeing around him in warm golden sunlight rays"
        )
        r = c.post("/api/generate/image", json={
            "prompt": long_prompt,
            "style": "cinematic",
            "aspect": "landscape",
            "quality": "standard",
            "prompt_mode": "exact",
            "verify_accuracy": True,
        })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["attempts"] == 2
        assert body["accuracy_score"] == 9
        assert body["native_width"] == 1024 and body["native_height"] == 576
        assert body["prompt_mode"] == "exact"
        assert "forest" in body["enhanced_prompt"].lower()
        assert len(captured_urls) == 2
        # Never double-enhance or send deprecated flux-realism!
        for u in captured_urls:
            assert "enhance=false" in u
            assert "flux-realism" not in u
            assert "width=1024&height=576" in u
        # Retry must use a different seed
        assert captured_urls[0] != captured_urls[1]


def test_settings_exposes_and_updates_image_accuracy_options(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        g = c.get("/api/settings")
        assert g.status_code == 200
        gj = g.json()
        assert gj["image_prompt_mode"] == "exact"
        assert gj["image_verify_accuracy"] is True
        assert "pollinations_public" in gj["configured_image_providers"]

        u = c.put("/api/settings", json={
            "image_prompt_mode": "balanced",
            "image_verify_accuracy": False,
            "image_max_attempts": 3,
        })
        assert u.status_code == 200
        uj = u.json()
        assert uj["image_prompt_mode"] == "balanced"
        assert uj["image_verify_accuracy"] is False
        assert uj["image_max_attempts"] == 3


def test_generate_image_audio_video_document_endpoints(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        # 1. Image generation (true 4K UHD PNG preserved through UploadService)
        img = c.post("/api/generate/image", json={
            "prompt": "A roaring lion charging through a sunlit jungle with deer and zebra",
            "style": "cinematic", "aspect": "landscape", "quality": "4k", "rich_scene": True,
        })
        assert img.status_code == 200, img.text
        ij = img.json()
        assert ij["upload_id"] and ij["width"] == 3840 and ij["height"] == 2160
        assert ij["quality"] == "4k" and ij["style"] == "cinematic"
        assert "golden-hour" in ij["enhanced_prompt"].lower() or "cinematic" in ij["enhanced_prompt"].lower()
        f = c.get(f"/api/files/{ij['upload_id']}")
        assert f.status_code == 200 and f.headers["content-type"] == "image/png"
        from io import BytesIO
        from PIL import Image
        with Image.open(BytesIO(f.content)) as saved:
            assert saved.size == (3840, 2160)

        # 2. Audio generation
        aud = c.post("/api/generate/audio", json={"prompt": "Welcome to OmniAI", "mode": "direct"})
        assert aud.status_code == 200, aud.text
        aj = aud.json()
        assert aj["upload_id"] and c.get(f"/api/files/{aj['upload_id']}").status_code == 200

        # 3. Video storyboard MP4 generation
        vid = c.post("/api/generate/video", json={"prompt": "How vector search works", "scene_count": 3})
        assert vid.status_code == 200, vid.text
        vj = vid.json()
        assert vj["upload_id"] and len(vj["scenes"]) == 3
        vf = c.get(f"/api/files/{vj['upload_id']}")
        assert vf.status_code == 200 and vf.headers["content-type"] == "video/mp4"

        # 4. Document DOCX generation + ChromaDB indexing
        doc = c.post("/api/generate/document", json={
            "prompt": "Architecture overview of ChromaDB",
            "doc_type": "report",
            "title": "ChromaDB Report",
            "index_in_chromadb": True,
        })
        assert doc.status_code == 200, doc.text
        dj = doc.json()
        assert dj["upload_id"] and dj["document_id"] and dj["chunks"] >= 1
        assert len(c.get("/api/documents").json()) == 1


def test_chat_inline_generate_image_tool_returns_generated_file(tmp_path):
    tool_msg = AIMessage(content="", tool_calls=[{
        "name": "generate_image",
        "args": {"prompt": "Neon cyberpunk cat", "style": "digital-art", "aspect": "square"},
        "id": "call_img_1",
    }])
    answer = scripted(tool_msg, "Here is your neon cyberpunk cat!")
    app = create_app(make_settings(tmp_path), answer_llm=answer, router_llm=scripted(route_json(["text"])))
    with TestClient(app) as c:
        r = c.post("/api/chat", json={"message": "create an image of a neon cyberpunk cat"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["generated_files"]) == 1
        gf = body["generated_files"][0]
        assert gf["generated_kind"] == "image" and gf["upload_id"]
        assert c.get(f"/api/files/{gf['upload_id']}").status_code == 200
