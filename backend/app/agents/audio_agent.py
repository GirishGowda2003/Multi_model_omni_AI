from __future__ import annotations

import asyncio

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.schemas.agents import AgentInput, AgentOutput
from app.schemas.common import AgentName, Modality, StepStatus
from app.services.audio_service import STT
from app.services.llm_service import LLMRuntime, text_of, usage_of
from app.services.upload_service import UploadService

MAX_TRANSCRIPT_CHARS = 60_000
SYSTEM = (
    "You are the Audio Agent of OmniAI. You are given the transcript of an audio file (produced by speech "
    "recognition, so it may contain errors). Do what the user asks: summarize it, answer questions about it, "
    "or return the transcript verbatim if they ask only for a transcription. Base answers only on the "
    "transcript, and say when it does not contain the answer."
)


class AudioAgent(BaseAgent):
    name = AgentName.AUDIO
    description = "Transcribe audio files, summarize them and answer questions about spoken content."
    modalities = [Modality.AUDIO]
    phase = 4

    def __init__(self, runtime: LLMRuntime, uploads: UploadService, stt: STT):
        self.runtime, self.uploads, self.stt = runtime, uploads, stt

    async def _run(self, data: AgentInput) -> AgentOutput:
        owner = data.context.get("owner_id", "anonymous")
        clips = [a for a in data.context.get("attachments", []) if a.get("kind") == "audio"][:3]
        if not clips:
            return AgentOutput(agent=self.name, status=StepStatus.ERROR, error="No audio attached.")
        transcripts, total_s = [], 0.0
        for a in clips:
            meta, raw = await asyncio.to_thread(self.uploads.read_bytes, owner, a["id"])
            t = await self.stt.transcribe(meta["filename"], raw)
            total_s += t.duration_s or 0.0
            transcripts.append((meta["filename"], t))
        if not any(t.text.strip() for _, t in transcripts):
            return AgentOutput(agent=self.name, status=StepStatus.SUCCESS,
                               content="No speech could be detected in the audio.", metadata={"transcript": ""})
        joined = "\n\n".join(f"[{name}]\n{t.text}" for name, t in transcripts)[:MAX_TRANSCRIPT_CHARS]
        reply = await self.runtime.answer.ainvoke([
            SystemMessage(content=SYSTEM),
            HumanMessage(content=f"Transcript:\n{joined}\n\nUser request: {data.user_message}")])
        usage = usage_of(reply)
        return AgentOutput(agent=self.name, status=StepStatus.SUCCESS, content=text_of(reply.content).strip(),
                           metadata={"transcript": joined, "language": transcripts[0][1].language,
                                     "audio_seconds": round(total_s, 1), **({"token_usage": usage} if usage else {})})
