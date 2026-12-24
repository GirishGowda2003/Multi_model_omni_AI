"""LLM provider abstraction + a runtime holder so models can be switched without a restart.

Providers: groq (real inference) | mock (deterministic offline model for tests / keyless runs).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.config import Settings, get_settings
from app.utils.errors import BadRequestError

logger = logging.getLogger(__name__)
Role = Literal["answer", "supervisor", "vision"]
SUPERVISOR_MARKER = "OMNI_SUPERVISOR_ROUTER"


def text_of(content: Any) -> str:
    """Flatten LangChain message content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "") for b in content if isinstance(b, (str, dict)))
    return str(content)


class MockChatModel(BaseChatModel):
    """Deterministic stand-in: routes to text (or to agents implied by the modalities line), echoes answers."""

    @property
    def _llm_type(self) -> str:
        return "omni-mock"

    def bind_tools(self, tools, **kwargs):  # tool-calling is a no-op for the mock
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        system = text_of(messages[0].content) if messages else ""
        last_msg = messages[-1].content if messages else ""
        last = text_of(last_msg)
        if SUPERVISOR_MARKER in system:
            agents = ["text"]
            for name, marker in (("image", "image"), ("audio", "audio"), ("video", "video"), ("rag", "document")):
                if re.search(rf"modalities present[^\n]*\b{marker}\b", system):
                    agents.append(name)
            if len(agents) > 1:
                agents.remove("text")
            text = json.dumps({"intent": "Mock routing", "agents": agents,
                               "reasoning": "mock provider routes by modality", "tasks": {}})
        elif isinstance(last_msg, list) and any(isinstance(b, dict) and b.get("type") == "image_url" for b in last_msg):
            n = sum(1 for b in last_msg if isinstance(b, dict) and b.get("type") == "image_url")
            text = f"[mock-vision] I received {n} image(s). {last}"
        else:
            text = f"[mock-llm] You said: {last}"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content=text, usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}))])


def get_chat_model(role: Role = "answer", settings: Settings | None = None, model: str | None = None) -> BaseChatModel:
    s = settings or get_settings()
    if s.llm_provider == "mock":
        return MockChatModel()
    from langchain_groq import ChatGroq  # lazy: mock mode needs no key

    assert s.groq_api_key is not None  # guaranteed by Settings.validate_for_runtime
    name = model or {"answer": s.llm_model, "supervisor": s.supervisor_model, "vision": s.vision_model}[role]
    return ChatGroq(
        model=name,
        api_key=s.groq_api_key,
        temperature=0.0 if role == "supervisor" else s.llm_temperature,
        max_tokens=None if role == "supervisor" else s.max_output_tokens,
        timeout=s.llm_timeout_s,
        max_retries=s.llm_max_retries,
    )


class LLMRuntime:
    """Holds the live chat models. Agents read `.answer/.router/.vision` on every call, so
    `switch()` takes effect immediately. Injected models (tests) are fixed and cannot be switched."""

    def __init__(self, settings: Settings, *, answer: BaseChatModel | None = None,
                 router: BaseChatModel | None = None, vision: BaseChatModel | None = None):
        self.settings = settings
        self._fixed = {"answer": answer, "supervisor": router, "vision": vision}
        self._names = {"answer": settings.llm_model, "supervisor": settings.supervisor_model, "vision": settings.vision_model}
        self._models: dict[str, BaseChatModel] = {}

    def _get(self, role: Role) -> BaseChatModel:
        if self._fixed[role] is not None:
            return self._fixed[role]  # type: ignore[return-value]
        if role not in self._models:
            self._models[role] = get_chat_model(role, self.settings, self._names[role])
        return self._models[role]

    @property
    def answer(self) -> BaseChatModel:
        return self._get("answer")

    @property
    def router(self) -> BaseChatModel:
        return self._get("supervisor")

    @property
    def vision(self) -> BaseChatModel:
        return self._get("vision")

    def switch(self, *, llm_model: str | None = None, supervisor_model: str | None = None,
               vision_model: str | None = None) -> None:
        allowed = set(self.settings.allowed_model_list)
        for role, name in (("answer", llm_model), ("supervisor", supervisor_model), ("vision", vision_model)):
            if name is None:
                continue
            if name not in allowed:
                raise BadRequestError(f"Model '{name}' is not in the allowed list.", details={"allowed": sorted(allowed)})
            self._names[role] = name
            self._models.pop(role, None)

    def info(self) -> dict:
        return {
            "provider": self.settings.llm_provider,
            "llm_model": self._names["answer"],
            "supervisor_model": self._names["supervisor"],
            "vision_model": self._names["vision"],
            "allowed_models": self.settings.allowed_model_list,
            "api_key_configured": bool(self.settings.groq_api_key) or self.settings.llm_provider == "mock",
            "context_token_budget": self.settings.context_token_budget,
            "history_window": self.settings.history_window,
            "max_output_tokens": self.settings.max_output_tokens,
            "reasoning_mode": self.settings.reasoning_mode,
            "rag_top_k": self.settings.rag_top_k,
            "memory_top_k": self.settings.memory_top_k,
            "enable_chat_memory": self.settings.enable_chat_memory,
            "image_gen_provider": self.settings.image_gen_provider,
            "image_prompt_mode": self.settings.image_prompt_mode,
            "image_verify_accuracy": self.settings.image_verify_accuracy,
            "image_max_attempts": self.settings.image_max_attempts,
            "image_min_accuracy_score": self.settings.image_min_accuracy_score,
        }


_JSON_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> dict:
    """Parse a JSON object from LLM output, tolerating code fences and surrounding prose."""
    cleaned = _JSON_FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def usage_of(message: Any) -> dict:
    u = getattr(message, "usage_metadata", None) or {}
    return {k: int(u.get(k, 0)) for k in ("input_tokens", "output_tokens", "total_tokens")} if u else {}
