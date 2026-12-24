from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.config import Settings
from app.schemas.agents import AgentInput, AgentOutput
from app.schemas.common import AgentName, Modality, StepStatus
from app.services.image_service import vision_content
from app.services.llm_service import LLMRuntime, text_of, usage_of
from app.services.upload_service import UploadService
from app.services.video_service import extract_frames

logger = logging.getLogger(__name__)
BATCH = 3  # frames per vision call (Groq qwen/qwen3.8-27b caps requests at 3 images)
FRAME_SYSTEM = ("You are the Video Agent's vision component. You see frames sampled from a video, with their "
                "timestamps. Briefly describe what is visible in each frame and any activity or change between "
                "them. Do not speculate beyond what is visible.")
SUMMARY_SYSTEM = ("You are the Video Agent of OmniAI. Using ONLY the timestamped frame descriptions (the video was "
                  "sampled, so events between frames are unknown), answer the user's request, or summarize the video "
                  "and its important activities if no specific question is asked. Reference timestamps where useful.")


class VideoAgent(BaseAgent):
    name = AgentName.VIDEO
    description = "Understand videos: sample key frames, identify activities, summarize and answer questions."
    modalities = [Modality.VIDEO]
    phase = 5

    def __init__(self, runtime: LLMRuntime, uploads: UploadService, settings: Settings):
        self.runtime, self.uploads, self.s = runtime, uploads, settings

    async def _run(self, data: AgentInput) -> AgentOutput:
        import base64

        owner = data.context.get("owner_id", "anonymous")
        vids = [a for a in data.context.get("attachments", []) if a.get("kind") == "video"]
        if not vids:
            return AgentOutput(agent=self.name, status=StepStatus.ERROR, error="No video attached.")
        meta = await asyncio.to_thread(self.uploads.get_meta, owner, vids[0]["id"])
        path = self.uploads.path_of(owner, meta)
        info, frames = await asyncio.to_thread(extract_frames, path, self.s.video_max_frames, self.s.max_video_seconds)

        descriptions, usage_total = [], {}
        for i in range(0, len(frames), BATCH):
            batch = frames[i:i + BATCH]
            stamps = ", ".join(f"frame {i + j + 1} at {f.t_seconds}s" for j, f in enumerate(batch))
            urls = ["data:image/jpeg;base64," + base64.b64encode(f.jpeg).decode() for f in batch]
            reply = await self.runtime.vision.ainvoke([
                SystemMessage(content=FRAME_SYSTEM),
                HumanMessage(content=vision_content(f"Frames in order: {stamps}.", urls))])
            descriptions.append(f"({stamps})\n{text_of(reply.content).strip()}")
            for k, v in usage_of(reply).items():
                usage_total[k] = usage_total.get(k, 0) + v

        summary = await self.runtime.answer.ainvoke([
            SystemMessage(content=SUMMARY_SYSTEM),
            HumanMessage(content=(f"Video: {meta['filename']}, {info.duration_s}s, {len(frames)} frames sampled.\n\n"
                                  + "\n\n".join(descriptions) + f"\n\nUser request: {data.user_message}"))])
        for k, v in usage_of(summary).items():
            usage_total[k] = usage_total.get(k, 0) + v
        return AgentOutput(agent=self.name, status=StepStatus.SUCCESS, content=text_of(summary.content).strip(),
                           metadata={"frames": [{"t": f.t_seconds} for f in frames], "duration_s": info.duration_s,
                                     **({"token_usage": usage_total} if usage_total else {})})
