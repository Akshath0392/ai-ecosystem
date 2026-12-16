from __future__ import annotations

import logging

from observability.metrics import metrics
from observability.events import events
from tools.base import BaseTool

logger = logging.getLogger("tools.registry")


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        self._tools[tool.name] = tool
        logger.info("Registered tool: %s", tool.name)

    def get(self, name: str) -> BaseTool:
        return self._tools[name]

    def execute(self, name: str, arguments: dict) -> str:
        tool = self._tools.get(name)
        if not tool:
            error = f"Unknown tool: {name}"
            logger.error(error)
            metrics.increment("tools.errors")
            return error

        logger.info("Executing tool: %s(%s)", name, arguments)
        metrics.increment(f"tools.{name}.calls")
        events.emit("tool_call", {"tool": name, "arguments": str(arguments)[:100]})

        try:
            with metrics.timer(f"tools.{name}.duration"):
                result = tool.execute(**arguments)
            logger.info("Tool %s returned: %s", name, result[:200])
            events.emit("tool_result", {"tool": name, "result": result[:100]})
            return result
        except Exception as e:
            error = f"Tool {name} failed: {e}"
            logger.error(error, exc_info=True)
            metrics.increment("tools.errors")
            events.emit("tool_error", {"tool": name, "error": str(e)})
            return error

    def to_openai_tools(self) -> list[dict]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def to_anthropic_tools(self) -> list[dict]:
        return [t.to_anthropic_schema() for t in self._tools.values()]

    def __len__(self):
        return len(self._tools)
