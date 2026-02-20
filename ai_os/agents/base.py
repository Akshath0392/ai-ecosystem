import logging
import time
from abc import ABC, abstractmethod

from memory.base import BaseMemory
from observability.tracer import tracer
from observability.metrics import metrics
from observability.events import events
from tools.registry import ToolRegistry


class BaseAgent(ABC):
    def __init__(
        self,
        name,
        tool_registry: ToolRegistry = None,
        memory: BaseMemory = None,
    ):
        self.name = name
        self.tool_registry = tool_registry
        self.memory = memory
        self.logger = logging.getLogger(f"agent.{name}")

    @abstractmethod
    def run(self, input_text, context=None):
        pass

    def recall(self, query: str, n_results: int = 3) -> str:
        """Search memory and format results as context string."""
        if not self.memory:
            return ""

        results = self.memory.search(query, n_results=n_results)
        if not results:
            return ""

        self.logger.info("Recalled %d memories for: %s", len(results), query[:50])
        metrics.increment(f"agent.{self.name}.memory_recalls", len(results))
        events.emit("memory_recall", {
            "agent": self.name,
            "query": query[:80],
            "results": len(results),
        })

        lines = ["Relevant context from previous runs:"]
        for entry in results:
            score = entry.get("score", 0)
            lines.append(f"- (relevance: {score:.2f}) {entry['content']}")
        return "\n".join(lines)

    def _timed_run(self, func, *args, **kwargs):
        span = tracer.start_span(f"agent.{self.name}", metadata={"agent": self.name})
        events.emit("agent_start", {"agent": self.name})
        metrics.increment(f"agent.{self.name}.calls")

        self.logger.info("Starting run")
        start = time.time()
        try:
            result = func(*args, **kwargs)
            elapsed = time.time() - start
            self.logger.info("Completed in %.2fs", elapsed)

            metrics.record_duration(f"agent.{self.name}.duration", elapsed)
            tracer.end_span(span, status="ok", metadata={"duration_s": round(elapsed, 3)})
            events.emit("agent_end", {
                "agent": self.name,
                "status": "ok",
                "duration_s": round(elapsed, 3),
            })
            return result
        except Exception:
            elapsed = time.time() - start
            self.logger.error("Failed after %.2fs", elapsed, exc_info=True)

            metrics.increment(f"agent.{self.name}.errors")
            metrics.record_duration(f"agent.{self.name}.duration", elapsed)
            tracer.end_span(span, status="error", metadata={"duration_s": round(elapsed, 3)})
            events.emit("agent_end", {
                "agent": self.name,
                "status": "error",
                "duration_s": round(elapsed, 3),
            })
            raise
