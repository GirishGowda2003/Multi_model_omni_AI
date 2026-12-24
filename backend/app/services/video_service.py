"""Video frame extraction with OpenCV: sample candidates uniformly, drop near-duplicates, cap the count."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from app.utils.errors import InvalidFileError

MAX_FRAME_SIDE = 768
DUPLICATE_CORRELATION = 0.97


@dataclass
class Frame:
    t_seconds: float
    jpeg: bytes


@dataclass
class VideoInfo:
    duration_s: float
    fps: float
    total_frames: int
    width: int
    height: int


def _hist(frame) -> "cv2.Mat":
    h = cv2.calcHist([cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)], [0, 1], None, [16, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def _encode(frame) -> bytes:
    h, w = frame.shape[:2]
    scale = MAX_FRAME_SIDE / max(h, w)
    if scale < 1:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise InvalidFileError("Could not encode a video frame.")
    return buf.tobytes()


def extract_frames(path: Path, max_frames: int, max_seconds: int) -> tuple[VideoInfo, list[Frame]]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise InvalidFileError("Video could not be opened (corrupt or unsupported codec).")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or fps > 240 or total <= 0:
            raise InvalidFileError("Video metadata is missing or invalid; cannot sample frames.")
        duration = total / fps
        if duration > max_seconds:
            raise InvalidFileError(f"Video is {duration:.0f}s long; the limit is {max_seconds}s.")
        n_candidates = min(total, max_frames * 3)
        indices = sorted({int(i * (total - 1) / max(n_candidates - 1, 1)) for i in range(n_candidates)})
        kept: list[tuple[int, object]] = []
        last_hist = None
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            hist = _hist(frame)
            if last_hist is not None and cv2.compareHist(last_hist, hist, cv2.HISTCMP_CORREL) > DUPLICATE_CORRELATION:
                continue
            kept.append((idx, frame))
            last_hist = hist
        if not kept:
            raise InvalidFileError("No frames could be decoded from this video.")
        if len(kept) > max_frames:  # thin evenly, always keeping first and last
            step = (len(kept) - 1) / (max_frames - 1) if max_frames > 1 else 0
            kept = [kept[round(i * step)] for i in range(max_frames)] if max_frames > 1 else kept[:1]
        frames = [Frame(round(i / fps, 2), _encode(f)) for i, f in kept]
        return VideoInfo(round(duration, 2), round(fps, 2), total, width, height), frames
    finally:
        cap.release()
