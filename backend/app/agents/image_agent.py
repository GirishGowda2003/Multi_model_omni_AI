from __future__ import annotations

import asyncio

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import BaseAgent
from app.schemas.agents import AgentInput, AgentOutput
from app.schemas.common import AgentName, Modality, StepStatus
from app.services.image_service import to_data_url, vision_content
from app.services.llm_service import LLMRuntime, text_of, usage_of
from app.services.upload_service import UploadService

MAX_IMAGES = 3  # Groq qwen/qwen3.8-27b caps requests at 3 images

SYSTEM = (
    "You are the Image Agent of OmniAI. Look carefully at the provided image(s). Answer the user's request "
    "about them. If no specific question is asked, give a detailed description, list the notable objects, "
    "and transcribe any visible text verbatim. For requests to read text (OCR), transcribe it exactly, "
    "preserving line breaks, and say if text is unclear rather than guessing. Never claim to see things "
    "that are not in the image."
)


class ImageAgent(BaseAgent):
    name = AgentName.IMAGE
    description = "Analyze images: description, object identification, visual Q&A and OCR text extraction."
    modalities = [Modality.IMAGE]
    phase = 3

    def __init__(self, runtime: LLMRuntime, uploads: UploadService):
        self.runtime, self.uploads = runtime, uploads

    async def _run(self, data: AgentInput) -> AgentOutput:
        owner = data.context.get("owner_id", "anonymous")
        images = [a for a in data.context.get("attachments", []) if a.get("kind") == "image"][:MAX_IMAGES]
        if not images:
            return AgentOutput(agent=self.name, status=StepStatus.ERROR, error="No image attached.")
        urls = []
        for a in images:
            _, raw = await asyncio.to_thread(self.uploads.read_bytes, owner, a["id"])
            urls.append(await asyncio.to_thread(to_data_url, raw))
        names = ", ".join(a.get("filename", "image") for a in images)
        prompt = f"Image file(s): {names}\n\nUser request: {data.user_message}"
        if data.task and data.task.strip() != data.user_message.strip():
            prompt += f"\n\nFocus: {data.task}"
        reply = await self.runtime.vision.ainvoke(
            [SystemMessage(content=SYSTEM), HumanMessage(content=vision_content(prompt, urls))])
        usage = usage_of(reply)
        return AgentOutput(agent=self.name, status=StepStatus.SUCCESS, content=text_of(reply.content).strip(),
                           metadata={"images": len(urls), **({"token_usage": usage} if usage else {})})
