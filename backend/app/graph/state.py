"""LangGraph state.

Only `messages` is meant to persist across turns (conversation memory). Everything else is
per-turn scratch space and is reset by the input classifier. Per-turn collections are stored as
plain JSON-able dicts so any checkpointer (memory now, Postgres later) can serialize them.
"""
from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

RESET_MARKER: dict[str, Any] = {"__reset__": True}


def accumulate(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Reducer: append updates (so parallel agents can each add one), or clear on RESET_MARKER."""
    left, right = left or [], right or []
    if right and right[0].get("__reset__"):
        return right[1:]
    return left + right


class OmniState(TypedDict, total=False):
    # request metadata
    request_id: str
    conversation_id: str
    user_input: str
    attachments: list[dict]
    owner_id: str
    doc_count: int
    stream: bool
    reasoning_mode: str
    memory_context: str
    # persisted memory
    messages: Annotated[list[AnyMessage], add_messages]
    # per-turn scratch
    modalities: list[str]
    unsupported_modalities: list[str]
    plan: dict
    agent_outputs: Annotated[list[dict], accumulate]
    trace: Annotated[list[dict], accumulate]
    usage: Annotated[list[dict], accumulate]
    draft_response: str
    final_response: str
