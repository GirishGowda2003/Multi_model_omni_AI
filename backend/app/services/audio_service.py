"""Speech-to-text (Groq Whisper) and text-to-speech (Edge TTS), both behind small interfaces."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Protocol

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import Settings
from app.services.upload_service import UploadService

logger = logging.getLogger(__name__)


@dataclass
class Transcript:
    text: str
    language: str | None = None
    duration_s: float | None = None


class STT(Protocol):
    async def transcribe(self, filename: str, data: bytes) -> Transcript: ...


class TTS(Protocol):
    async def synthesize(self, text: str) -> bytes: ...


def _transient(exc: BaseException) -> bool:
    if isinstance(exc, (ImportError, ValueError, TypeError)):
        return False
    status = getattr(exc, "status_code", None)
    return status is None or status == 429 or status >= 500  # network errors, rate limits, server errors


_retry = retry(retry=retry_if_exception(_transient), stop=stop_after_attempt(3),
               wait=wait_exponential(multiplier=0.5, max=4), reraise=True)


class GroqSTT:
    def __init__(self, api_key: str, model: str, timeout: float = 120.0):
        from groq import AsyncGroq
        self.client = AsyncGroq(api_key=api_key, timeout=timeout, max_retries=0)
        self.model = model

    @_retry
    async def transcribe(self, filename: str, data: bytes) -> Transcript:
        r = await self.client.audio.transcriptions.create(
            file=(filename, data), model=self.model, response_format="verbose_json", temperature=0.0)
        return Transcript(text=(r.text or "").strip(), language=getattr(r, "language", None),
                          duration_s=getattr(r, "duration", None))


class MockSTT:
    async def transcribe(self, filename: str, data: bytes) -> Transcript:
        return Transcript(text=f"[mock transcript of {filename}, {len(data)} bytes]", language="en", duration_s=0.0)


class EdgeTTS:
    def __init__(self, voice: str, timeout: float = 60.0):
        self.voice, self.timeout = voice, timeout

    @_retry
    async def synthesize(self, text: str) -> bytes:
        import asyncio
        import edge_tts

        async def _run() -> bytes:
            audio = bytearray()
            async for chunk in edge_tts.Communicate(text, self.voice).stream():
                if chunk["type"] == "audio":
                    audio.extend(chunk["data"])
            if not audio:
                raise RuntimeError("TTS returned no audio")
            return bytes(audio)

        return await asyncio.wait_for(_run(), self.timeout)


class MockTTS:
    async def synthesize(self, text: str) -> bytes:
        return b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" + b"\x00" * 64  # recognisable as mp3


def build_stt(settings: Settings) -> STT:
    if settings.stt_provider == "mock" or settings.llm_provider == "mock":
        return MockSTT()
    assert settings.groq_api_key is not None
    return GroqSTT(settings.groq_api_key.get_secret_value(), settings.whisper_model)


def build_tts(settings: Settings) -> TTS:
    if settings.tts_provider == "mock" or settings.llm_provider == "mock":
        return MockTTS()
    return EdgeTTS(settings.tts_voice)


_MD = [(re.compile(r"```.*?```", re.S), " code omitted. "), (re.compile(r"`([^`]*)`"), r"\1"),
       (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"), (re.compile(r"[*_#>~|]+"), ""), (re.compile(r"\s+"), " ")]


def speakable(text: str, max_chars: int) -> str:
    for pat, rep in _MD:
        text = pat.sub(rep, text)
    text = text.strip()
    return text[:max_chars].rsplit(" ", 1)[0] if len(text) > max_chars else text


class TTSService:
    def __init__(self, tts: TTS, uploads: UploadService, settings: Settings):
        self.tts, self.uploads, self.s = tts, uploads, settings

    async def speak_to_upload(self, owner: str, text: str) -> dict:
        clean = speakable(text, self.s.tts_max_chars)
        if not clean:
            raise ValueError("nothing to speak")
        audio = await self.tts.synthesize(clean)
        return await self.uploads.save(owner, "speech.mp3", audio, source="generated")
