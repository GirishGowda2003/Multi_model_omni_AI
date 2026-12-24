from io import BytesIO

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from app.services.video_service import extract_frames
from app.utils.errors import InvalidFileError
from app.utils.files import sanitize_filename, sniff
from tests.conftest import flat_text, make_settings, png_bytes, route_json, scripted

MP3 = b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" + b"\x00" * 64
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 40


def up(c, name, data, headers=None):
    return c.post("/api/uploads", files={"file": (name, data)}, headers=headers or {})


def make_video(path, segments=4, frames_per=15, fps=15, size=(160, 120)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)]
    for s in range(segments):
        frame = np.zeros((size[1], size[0], 3), np.uint8)
        frame[:] = colors[s % len(colors)]
        cv2.circle(frame, (20 + s * 30, 60), 15, (255, 255, 255), -1)
        for _ in range(frames_per):
            w.write(frame)
    w.release()
    return path


# ---- upload validation ---------------------------------------------------------------------
def test_upload_accepts_valid_png_and_reports_kind(client):
    r = up(client, "cat.png", png_bytes())
    assert r.status_code == 201 and r.json()["kind"] == "image" and r.json()["mime"] in ("image/png", "image/jpeg")


@pytest.mark.parametrize("name,data,status", [
    ("evil.png", b"MZ\x90\x00" + b"\x00" * 100, 400),        # executable disguised as an image
    ("empty.png", b"", 400),
    ("notes.txt", b"hello world, plain text", 400),
    ("a.zip", b"PK\x03\x04" + b"\x00" * 50, 400),            # zip that is not a docx
    ("photo.pdf", png_bytes(), 400),                          # content/extension mismatch
    ("broken.png", b"\x89PNG\r\n\x1a\n" + b"garbage" * 10, 400),  # right magic bytes, undecodable
])
def test_upload_rejects_bad_files(client, name, data, status):
    r = up(client, name, data)
    assert r.status_code == status and r.json()["error"] == "invalid_file"


def test_decompression_bomb_is_rejected(client):
    b = BytesIO()
    Image.new("1", (12000, 12000)).save(b, "PNG")  # 144M pixels, tiny on disk
    assert b.tell() < 5_000_000
    r = up(client, "bomb.png", b.getvalue())
    assert r.status_code == 400


def test_size_limit_enforced_per_kind(tmp_path):
    app = create_app(make_settings(tmp_path, max_image_mb=1))
    with TestClient(app) as c:
        big = BytesIO()
        Image.frombytes("RGB", (1200, 1200), np.random.bytes(1200 * 1200 * 3)).save(big, "PNG")
        assert big.tell() > 1_000_000
        r = up(c, "big.png", big.getvalue())
        assert r.status_code == 413 and r.json()["error"] == "file_too_large"


def test_hostile_filenames_are_sanitized_and_never_used_for_storage(client, tmp_path):
    r = up(client, "../../etc/passwd.png", png_bytes())
    assert r.status_code == 201 and "/" not in r.json()["filename"] and ".." not in r.json()["filename"]
    stored = list((tmp_path / "up").rglob("*.*"))
    assert stored and all(p.resolve().is_relative_to((tmp_path / "up").resolve()) for p in stored)
    assert all(len(p.name) > 30 for p in stored)  # uuid names, not user names


def test_sanitize_filename_cases():
    assert sanitize_filename("../../a b$%.png") == "a b__.png"
    assert sanitize_filename("") == "file" and sanitize_filename("....") == "file"
    assert len(sanitize_filename("x" * 500 + ".png")) <= 100


def test_exif_gps_is_stripped_on_upload(client, tmp_path):
    img = Image.new("RGB", (40, 40), (10, 20, 30))
    exif = Image.Exif()
    exif[0x010F] = "SecretCameraMaker"
    b = BytesIO()
    img.save(b, "JPEG", exif=exif)
    assert b"SecretCameraMaker" in b.getvalue()
    up(client, "p.jpg", b.getvalue())
    stored = next((tmp_path / "up").rglob("*.jpg"))
    assert b"SecretCameraMaker" not in stored.read_bytes()


def test_files_are_private_to_their_owner(tmp_path):
    app = create_app(make_settings(tmp_path, api_keys="key-a,key-b"))
    with TestClient(app) as c:
        fid = up(c, "x.png", png_bytes(), {"X-API-Key": "key-a"}).json()["id"]
        assert c.get(f"/api/files/{fid}", headers={"X-API-Key": "key-a"}).status_code == 200
        assert c.get(f"/api/files/{fid}", headers={"X-API-Key": "key-b"}).status_code == 404
        assert c.delete(f"/api/files/{fid}", headers={"X-API-Key": "key-b"}).status_code == 404
        # attaching someone else's file to a chat is indistinguishable from a missing file
        r = c.post("/api/chat", json={"message": "hi", "attachment_ids": [fid]}, headers={"X-API-Key": "key-b"})
        assert r.status_code == 404


def test_sniff_detects_core_types():
    assert sniff(MP3).kind == "audio" and sniff(WAV).kind == "audio"
    assert sniff(b"%PDF-1.4 ...").kind == "document"
    assert sniff(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 8).kind == "video"
    assert sniff(b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 8).kind == "audio"


# ---- image ---------------------------------------------------------------------------------------
def test_image_endpoint_sends_real_image_block_to_vision_model(tmp_path):
    vision = scripted("A red rectangle.")
    with TestClient(create_app(make_settings(tmp_path), vision_llm=vision)) as c:
        r = c.post("/api/image/analyze", files={"file": ("red.png", png_bytes())}, data={"question": "What colour?"})
    assert r.status_code == 200 and r.json()["answer"] == "A red rectangle."
    content = vision.calls[0][1][1]  # [system, human]; human content is the block list
    blocks = content if isinstance(content, list) else []
    assert blocks[0]["type"] == "text" and "What colour?" in blocks[0]["text"]
    assert blocks[1]["type"] == "image_url" and blocks[1]["image_url"]["url"].startswith("data:image/")


def test_image_endpoint_rejects_non_image(client):
    r = client.post("/api/image/analyze", files={"file": ("a.mp3", MP3)})
    assert r.status_code == 400 and "accepts image" in r.json()["message"]


def test_chat_with_image_attachment_routes_to_image_agent_even_if_router_says_text(tmp_path):
    vision, answer = scripted("It is a red box."), scripted("text part", "Fused: red box.")
    app = create_app(make_settings(tmp_path), vision_llm=vision, answer_llm=answer, router_llm=scripted(route_json(["text"])))
    with TestClient(app) as c:
        fid = up(c, "red.png", png_bytes()).json()["id"]
        r = c.post("/api/chat", json={"message": "what is in this picture?", "attachment_ids": [fid]})
    body = r.json()
    assert r.status_code == 200 and set(body["agents_used"]) == {"text", "image"}
    assert "image" in body["modalities"] and vision.calls


# ---- audio ---------------------------------------------------------------------------------------
def test_audio_transcribe_and_ask_with_tts(tmp_path):
    answer = scripted("The speaker talks about testing.")
    with TestClient(create_app(make_settings(tmp_path), answer_llm=answer)) as c:
        t = c.post("/api/audio/transcribe", files={"file": ("a.mp3", MP3)})
        assert t.status_code == 200 and "mock transcript" in t.json()["text"]
        r = c.post("/api/audio/ask", files={"file": ("a.mp3", MP3)}, data={"question": "Summarize", "speak": "true"})
        body = r.json()
        assert r.status_code == 200 and body["answer"] == "The speaker talks about testing."
        assert "mock transcript" in flat_text(answer.calls[0]) and body["audio_file_id"]
        audio = c.get(f"/api/files/{body['audio_file_id']}")
        assert audio.status_code == 200 and audio.headers["content-type"] == "audio/mpeg"


def test_chat_speak_returns_audio_file_id(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as c:
        r = c.post("/api/chat", json={"message": "Say hello **loudly**", "speak": True}).json()
    assert r["audio_file_id"] and any(t["node"] == "text_to_speech" for t in r["trace"])


def test_tts_failure_does_not_fail_the_chat(tmp_path):
    class BadTTS:
        async def synthesize(self, text): raise RuntimeError("no network")
    with TestClient(create_app(make_settings(tmp_path), tts=BadTTS())) as c:
        r = c.post("/api/chat", json={"message": "hello", "speak": True})
    assert r.status_code == 200 and r.json()["audio_file_id"] is None
    assert any(t["node"] == "text_to_speech" and t["status"] == "error" for t in r.json()["trace"])


# ---- video ---------------------------------------------------------------------------------------
def test_extract_frames_drops_duplicates_and_caps_count(tmp_path):
    p = make_video(tmp_path / "v.mp4", segments=4, frames_per=15)
    info, frames = extract_frames(p, max_frames=8, max_seconds=60)
    assert 3 <= len(frames) <= 8                      # 60 near-identical-in-groups frames collapse to the scene changes
    assert len(frames) < 12                           # far fewer than candidates (24)
    assert info.duration_s == pytest.approx(4.0, abs=0.2)
    assert all(f.jpeg[:2] == b"\xff\xd8" for f in frames)
    assert [f.t_seconds for f in frames] == sorted(f.t_seconds for f in frames)
    _, capped = extract_frames(p, max_frames=2, max_seconds=60)
    assert len(capped) == 2


def test_extract_frames_rejects_too_long_and_corrupt(tmp_path):
    p = make_video(tmp_path / "v.mp4", segments=2, frames_per=30, fps=15)  # 4 s
    with pytest.raises(InvalidFileError, match="limit"):
        extract_frames(p, 4, max_seconds=2)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200)
    with pytest.raises(InvalidFileError):
        extract_frames(bad, 4, 60)


def test_video_endpoint_batches_frames_to_vision_then_summarizes(tmp_path):
    vision, answer = scripted("frame description"), scripted("Video summary text.")
    vid = make_video(tmp_path / "v.mp4", segments=4).read_bytes()
    with TestClient(create_app(make_settings(tmp_path), vision_llm=vision, answer_llm=answer)) as c:
        r = c.post("/api/video/analyze", files={"file": ("v.mp4", vid)}, data={"question": "What happens?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "Video summary text." and body["metadata"]["duration_s"] > 3
    n_frames = len(body["metadata"]["frames"])
    sent = sum(1 for call in vision.calls for b in call[1][1] if isinstance(b, dict) and b.get("type") == "image_url") \
        if isinstance(vision.calls[0][1][1], list) else 0
    assert sent == n_frames and len(vision.calls) == -(-n_frames // 3)
    assert "frame description" in flat_text(answer.calls[0])


def test_valid_zip_that_is_not_a_docx_is_rejected(client):
    import zipfile
    b = BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("payload.exe", b"MZ" + b"\x00" * 100)
        z.writestr("[Content_Types].xml", "<Types/>")
    r = up(client, "report.docx", b.getvalue())
    assert r.status_code == 400 and r.json()["error"] == "invalid_file"
