"""Load tools from external MCP servers (config: OMNI_MCP_SERVERS JSON). MCP tools are treated as
sensitive (human approval required) unless explicitly listed in OMNI_MCP_AUTO_APPROVE."""
from __future__ import annotations

import json
import logging

from app.config import Settings
from app.tools.base import Tool, ToolContext

logger = logging.getLogger(__name__)


async def load_mcp_tools(settings: Settings, taken_names: set[str]) -> list[Tool]:
    if not settings.mcp_servers.strip():
        return []
    from langchain_mcp_adapters.client import MultiServerMCPClient

    try:
        cfg = json.loads(settings.mcp_servers)
        for spec in cfg.values():
            spec.setdefault("transport", "stdio")
        lc_tools = await MultiServerMCPClient(cfg).get_tools()
    except Exception as exc:  # noqa: BLE001 - a broken MCP server must not stop the app
        logger.error("MCP tool loading failed: %s: %s", type(exc).__name__, exc)
        return []
    out: list[Tool] = []
    for t in lc_tools:
        if t.name in taken_names:
            logger.warning("Skipping MCP tool %s: name already in use", t.name)
            continue

        async def handler(ctx: ToolContext, args: dict, _t=t) -> str:
            res = await _t.ainvoke(args)
            return res if isinstance(res, str) else json.dumps(res, default=str)

        out.append(Tool(name=t.name, description=t.description or "", handler=handler, lc_tool=t,
                        sensitive=t.name not in settings.mcp_auto_approve_set))
    logger.info("Loaded %d MCP tools: %s", len(out), [t.name for t in out])
    return out
