from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start_time: float
    end_time: float | None = None
    status: str = "in_progress"
    metadata: dict = field(default_factory=dict)
    children: list["Span"] = field(default_factory=list)

    @property
    def duration_ms(self) -> float | None:
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000


class Tracer:
    def __init__(self):
        self.reset()

    def reset(self):
        self._traces: dict[str, Span] = {}
        self._spans: dict[str, Span] = {}
        self._span_stack: list[str] = []
        self._current_trace_id: str | None = None

    def start_trace(self, name: str, metadata: dict = None) -> Span:
        trace_id = uuid.uuid4().hex[:12]
        self._current_trace_id = trace_id

        root = Span(
            trace_id=trace_id,
            span_id=trace_id,
            parent_id=None,
            name=name,
            start_time=time.time(),
            metadata=metadata or {},
        )

        self._traces[trace_id] = root
        self._spans[trace_id] = root
        self._span_stack = [trace_id]
        return root

    def start_span(self, name: str, metadata: dict = None) -> Span:
        parent_id = self._span_stack[-1] if self._span_stack else None
        span_id = uuid.uuid4().hex[:12]

        span = Span(
            trace_id=self._current_trace_id or "no_trace",
            span_id=span_id,
            parent_id=parent_id,
            name=name,
            start_time=time.time(),
            metadata=metadata or {},
        )

        self._spans[span_id] = span
        if parent_id and parent_id in self._spans:
            self._spans[parent_id].children.append(span)

        self._span_stack.append(span_id)
        return span

    def end_span(self, span: Span, status: str = "ok", metadata: dict = None):
        span.end_time = time.time()
        span.status = status
        if metadata:
            span.metadata.update(metadata)
        if self._span_stack and self._span_stack[-1] == span.span_id:
            self._span_stack.pop()

    def end_trace(self, status: str = "ok", metadata: dict = None) -> Span | None:
        if not self._current_trace_id:
            return None
        root = self._traces.get(self._current_trace_id)
        if root:
            self.end_span(root, status, metadata)
        self._current_trace_id = None
        self._span_stack = []
        return root

    def current_trace(self) -> Span | None:
        if self._current_trace_id:
            return self._traces.get(self._current_trace_id)
        return None

    def all_traces(self) -> list[Span]:
        return list(self._traces.values())

    def format_trace_tree(self, span: Span = None, indent: int = 0) -> str:
        if span is None:
            span = self.current_trace() or (
                self.all_traces()[-1] if self.all_traces() else None
            )
        if span is None:
            return "(no trace)"

        prefix = "  " * indent
        dur = f"{span.duration_ms:.1f}ms" if span.duration_ms is not None else "..."
        status_icon = {"ok": "+", "error": "!", "in_progress": "~"}.get(
            span.status, "?"
        )

        meta_parts = []
        for k, v in span.metadata.items():
            meta_parts.append(f"{k}={v}")
        meta_str = f" [{', '.join(meta_parts)}]" if meta_parts else ""

        line = f"{prefix}[{status_icon}] {span.name} ({dur}){meta_str}"
        lines = [line]

        for child in span.children:
            lines.append(self.format_trace_tree(child, indent + 1))

        return "\n".join(lines)


# Global singleton
tracer = Tracer()
