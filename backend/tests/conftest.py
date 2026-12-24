from __future__ import annotations

import json
import os
from io import BytesIO
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from PIL import Image

from app.agents.supervisor import SupervisorAgent
from app.config import Settings
from app.container import build_container
from app.graph.workflow import build_workflow
from app.main import create_app
from app.services.chat_service import ChatService


class ScriptedModel(BaseChatModel):
    """Returns queued replies (last repeats; str or AIMessage), records calls, can raise on demand."""

    replies: list[Any] = []
    raise_error: bool = False
    calls: list[list[Any]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kw) -> ChatResult:
        self.calls.append([(type(m).__name__, m.content if not isinstance(m.content, str) else m.content) for m in messages])
        if self.raise_error:
            raise ConnectionError("simulated provider outage")
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        msg = r if isinstance(r, AIMessage) else AIMessage(content=r, usage_metadata={
            "input_tokens": 7, "output_tokens": 3, "total_tokens": 10})
        return ChatResult(generations=[ChatGeneration(message=msg)])


def scripted(*replies, raise_error: bool = False) -> ScriptedModel:
    return ScriptedModel(replies=list(replies), raise_error=raise_error, calls=[])


def route_json(agents: list[str], intent: str = "test intent") -> str:
    return json.dumps({"intent": intent, "agents": agents, "reasoning": "r", "tasks": {a: f"do {a}" for a in agents}})


TEST_DB_URL = os.environ.get("OMNI_TEST_DATABASE_URL")  # e.g. postgresql+psycopg://omni:omni@localhost/omni


@pytest.fixture(autouse=True)
def _clean_external_db():
    """When running against PostgreSQL, start every test from an empty schema."""
    if TEST_DB_URL:
        from sqlalchemy import create_engine, text
        eng = create_engine(TEST_DB_URL)
        with eng.begin() as conn:
            conn.execute(text("DROP SCHEMA public CASCADE"))
            conn.execute(text("CREATE SCHEMA public"))
        eng.dispose()
    yield


def make_settings(tmp_path, **kw) -> Settings:
    base = dict(llm_provider="mock", environment="development", api_keys="", rate_limit_per_minute=0,
                database_url=TEST_DB_URL or f"sqlite:///{tmp_path}/t.db", upload_dir=str(tmp_path / "up"),
                chroma_dir=str(tmp_path / "chroma"), embedding_provider="hash")
    base.update(kw)
    return Settings(_env_file=None, **base)


def png_bytes(color=(200, 30, 30), size=(64, 48)) -> bytes:
    b = BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


def flat_text(call) -> str:
    return " | ".join(f"{k}:{v}" for k, v in call)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


async def chat_service_with(tmp_path, extra_agents=(), **overrides):
    """Container + (optionally) extra/stub agents registered and the graph rebuilt."""
    c = await build_container(make_settings(tmp_path), **overrides)
    for a in extra_agents:
        c.registry._agents[a.name] = a
    if extra_agents:
        graph = build_workflow(c.registry, SupervisorAgent(c.runtime, c.registry), c.runtime)
        c.chat = ChatService(graph, c.repo, c.uploads, c.documents, c.tts)
    return c
