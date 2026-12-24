"""Tool layer: registry + executor with a human-approval gate for sensitive tools."""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ValidationError

from app.database.repository import Repository

logger = logging.getLogger(__name__)


@dataclass
class ToolContext:
    owner_id: str
    conversation_id: str | None
    services: Any  # the app container (documents service etc.)


@dataclass
class Tool:
    name: str
    description: str
    handler: Callable[[ToolContext, dict], Awaitable[str]]
    args_model: type[BaseModel] | None = None
    sensitive: bool = False
    lc_tool: BaseTool | None = None  # pre-built binding (MCP tools)

    def binding(self) -> BaseTool:
        if self.lc_tool is not None:
            return self.lc_tool

        def _noop(**_: Any) -> str:  # schema-only: execution always goes through ToolExecutor
            raise RuntimeError("tools must be executed via ToolExecutor")

        return StructuredTool.from_function(func=_noop, name=self.name, description=self.description,
                                            args_schema=self.args_model)


@dataclass
class ToolResult:
    status: str  # ok | error | pending_approval
    content: str
    approval_id: str | None = None
    tool: str = ""
    args: dict = field(default_factory=dict)


class ToolExecutor:
    def __init__(self, tools: list[Tool], repo: Repository, services: Any = None):
        self.tools = {t.name: t for t in tools}
        self.repo = repo
        self.services = services

    def bindings(self) -> list[BaseTool]:
        return [t.binding() for t in self.tools.values()]

    def names(self) -> list[str]:
        return list(self.tools)

    async def _invoke(self, tool: Tool, args: dict, ctx: ToolContext) -> str:
        if tool.args_model is not None:
            args = tool.args_model.model_validate(args).model_dump()
        return str(await tool.handler(ctx, args))

    async def execute(self, name: str, args: dict, ctx: ToolContext) -> ToolResult:
        """Run a tool on behalf of the model. Sensitive tools are NOT run: an approval is recorded instead."""
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult("error", f"Unknown tool '{name}'.", tool=name, args=args)
        try:
            if tool.args_model is not None:
                tool.args_model.model_validate(args)  # reject bad args before creating approvals
        except ValidationError as exc:
            return ToolResult("error", f"Invalid arguments: {exc.errors()[0]['msg']}", tool=name, args=args)
        if tool.sensitive:
            ap = self.repo.create_approval(id=uuid.uuid4().hex, owner_id=ctx.owner_id,
                                           conversation_id=ctx.conversation_id, tool=name, args=args)
            logger.info("Tool %s requires approval (%s)", name, ap["id"])
            return ToolResult("pending_approval",
                              f"This action requires human approval and has NOT been performed. "
                              f"Approval request {ap['id']} was created; tell the user to approve or deny it.",
                              approval_id=ap["id"], tool=name, args=args)
        try:
            return ToolResult("ok", await self._invoke(tool, args, ctx), tool=name, args=args)
        except Exception as exc:  # noqa: BLE001 - tool failures are reported to the model, not raised
            logger.warning("Tool %s failed: %s", name, exc)
            return ToolResult("error", f"Tool failed: {type(exc).__name__}: {exc}", tool=name, args=args)

    async def run_approved(self, approval: dict, ctx: ToolContext) -> ToolResult:
        """Execute a previously approved sensitive call (caller must have claimed the approval)."""
        tool = self.tools.get(approval["tool"])
        if tool is None:
            return ToolResult("error", f"Tool '{approval['tool']}' is no longer available.", tool=approval["tool"])
        try:
            return ToolResult("ok", await self._invoke(tool, approval["args"], ctx), tool=tool.name, args=approval["args"])
        except Exception as exc:  # noqa: BLE001
            return ToolResult("error", f"Tool failed: {type(exc).__name__}: {exc}", tool=tool.name, args=approval["args"])
