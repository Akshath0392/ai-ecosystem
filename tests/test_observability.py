"""Tests for ai_os/observability/ — Tracer, MetricsCollector, EventBus, dashboard."""

import time

import pytest

from observability.tracer import Tracer, Span
from observability.metrics import MetricsCollector, TimerContext
from observability.events import EventBus, Event
from observability.dashboard import print_dashboard, print_trace_tree


# ===================================================================
# Tracer
# ===================================================================

class TestSpan:
    def test_duration_ms_none_when_not_ended(self):
        span = Span(
            trace_id="t1",
            span_id="s1",
            parent_id=None,
            name="test",
            start_time=time.time(),
        )
        assert span.duration_ms is None

    def test_duration_ms_computed(self):
        now = time.time()
        span = Span(
            trace_id="t1",
            span_id="s1",
            parent_id=None,
            name="test",
            start_time=now,
            end_time=now + 0.5,
        )
        assert abs(span.duration_ms - 500.0) < 1.0


class TestTracer:
    def setup_method(self):
        self.tracer = Tracer()

    def test_initial_state(self):
        assert self.tracer.all_traces() == []
        assert self.tracer.current_trace() is None

    def test_start_trace(self):
        root = self.tracer.start_trace("pipeline")
        assert root.name == "pipeline"
        assert root.status == "in_progress"
        assert self.tracer.current_trace() is root

    def test_end_trace(self):
        self.tracer.start_trace("pipeline")
        root = self.tracer.end_trace(status="ok", metadata={"steps": 3})
        assert root.status == "ok"
        assert root.end_time is not None
        assert root.metadata["steps"] == 3
        assert self.tracer.current_trace() is None

    def test_end_trace_without_start(self):
        result = self.tracer.end_trace()
        assert result is None

    def test_start_and_end_span(self):
        self.tracer.start_trace("pipeline")
        span = self.tracer.start_span("step1", metadata={"agent": "planner"})
        assert span.name == "step1"
        self.tracer.end_span(span, status="ok")
        assert span.status == "ok"
        assert span.end_time is not None

    def test_span_nesting(self):
        root = self.tracer.start_trace("pipeline")
        child = self.tracer.start_span("child")
        grandchild = self.tracer.start_span("grandchild")

        # grandchild's parent should be child
        assert grandchild.parent_id == child.span_id
        # child's parent should be root
        assert child.parent_id == root.span_id

        self.tracer.end_span(grandchild)
        self.tracer.end_span(child)
        self.tracer.end_trace()

        assert len(root.children) == 1
        assert len(root.children[0].children) == 1

    def test_all_traces_returns_list(self):
        self.tracer.start_trace("t1")
        self.tracer.end_trace()
        self.tracer.start_trace("t2")
        self.tracer.end_trace()
        assert len(self.tracer.all_traces()) == 2

    def test_reset(self):
        self.tracer.start_trace("t1")
        self.tracer.start_span("s1")
        self.tracer.reset()
        assert self.tracer.all_traces() == []
        assert self.tracer.current_trace() is None

    def test_format_trace_tree_no_trace(self):
        result = self.tracer.format_trace_tree()
        assert result == "(no trace)"

    def test_format_trace_tree_with_spans(self):
        self.tracer.start_trace("pipeline")
        span = self.tracer.start_span("agent.planner")
        self.tracer.end_span(span, status="ok")
        self.tracer.end_trace(status="ok")

        tree = self.tracer.format_trace_tree()
        assert "pipeline" in tree
        assert "agent.planner" in tree
        assert "[+]" in tree  # ok status icon

    def test_format_trace_tree_error_status(self):
        self.tracer.start_trace("pipeline")
        span = self.tracer.start_span("failing")
        self.tracer.end_span(span, status="error")
        self.tracer.end_trace(status="error")

        tree = self.tracer.format_trace_tree()
        assert "[!]" in tree  # error status icon

    def test_span_without_active_trace(self):
        span = self.tracer.start_span("orphan")
        assert span.trace_id == "no_trace"


# ===================================================================
# MetricsCollector
# ===================================================================

class TestMetricsCollector:
    def setup_method(self):
        self.m = MetricsCollector()

    def test_initial_counter_is_zero(self):
        assert self.m.get_counter("anything") == 0

    def test_increment(self):
        self.m.increment("calls")
        self.m.increment("calls")
        assert self.m.get_counter("calls") == 2

    def test_increment_by_value(self):
        self.m.increment("hits", 5)
        assert self.m.get_counter("hits") == 5

    def test_record_duration(self):
        self.m.record_duration("step.time", 1.5)
        self.m.record_duration("step.time", 2.5)
        stats = self.m.get_duration_stats("step.time")
        assert stats["count"] == 2
        assert stats["total"] == 4.0
        assert stats["avg"] == 2.0
        assert stats["min"] == 1.5
        assert stats["max"] == 2.5

    def test_duration_stats_empty(self):
        stats = self.m.get_duration_stats("unknown")
        assert stats["count"] == 0
        assert stats["total"] == 0

    def test_set_gauge(self):
        self.m.set_gauge("memory.entries", 42)
        summary = self.m.summary()
        assert summary["gauges"]["memory.entries"] == 42

    def test_gauge_overwrites(self):
        self.m.set_gauge("g", 1)
        self.m.set_gauge("g", 2)
        assert self.m.summary()["gauges"]["g"] == 2

    def test_timer_context_manager(self):
        with self.m.timer("my_op"):
            time.sleep(0.05)
        stats = self.m.get_duration_stats("my_op")
        assert stats["count"] == 1
        assert stats["total"] >= 0.04  # allow small timing variance

    def test_summary_structure(self):
        self.m.increment("c")
        self.m.record_duration("d", 1.0)
        self.m.set_gauge("g", 10)
        s = self.m.summary()
        assert "counters" in s
        assert "durations" in s
        assert "gauges" in s

    def test_format_summary_empty(self):
        result = self.m.format_summary()
        assert result == ""

    def test_format_summary_non_empty(self):
        self.m.increment("pipeline.runs")
        self.m.record_duration("pipeline.duration", 1.23)
        self.m.set_gauge("pipeline.last_steps", 3)
        result = self.m.format_summary()
        assert "COUNTERS" in result
        assert "DURATIONS" in result
        assert "GAUGES" in result

    def test_reset(self):
        self.m.increment("c")
        self.m.record_duration("d", 1)
        self.m.set_gauge("g", 5)
        self.m.reset()
        assert self.m.get_counter("c") == 0
        assert self.m.get_duration_stats("d")["count"] == 0
        assert self.m.summary()["gauges"] == {}


# ===================================================================
# EventBus
# ===================================================================

class TestEventBus:
    def setup_method(self):
        self.bus = EventBus()

    def test_emit_records_history(self):
        self.bus.emit("test_event", {"key": "value"})
        history = self.bus.history()
        assert len(history) == 1
        assert history[0].event_type == "test_event"
        assert history[0].data == {"key": "value"}

    def test_emit_no_data(self):
        self.bus.emit("empty_event")
        assert self.bus.history()[0].data == {}

    def test_history_filtered_by_type(self):
        self.bus.emit("alpha")
        self.bus.emit("beta")
        self.bus.emit("alpha")
        assert len(self.bus.history("alpha")) == 2
        assert len(self.bus.history("beta")) == 1

    def test_subscribe_handler_called(self):
        received = []
        self.bus.subscribe("my_event", lambda e: received.append(e))
        self.bus.emit("my_event", {"x": 1})
        assert len(received) == 1
        assert received[0].data["x"] == 1

    def test_handler_not_called_for_other_events(self):
        received = []
        self.bus.subscribe("alpha", lambda e: received.append(e))
        self.bus.emit("beta")
        assert len(received) == 0

    def test_wildcard_handler(self):
        received = []
        self.bus.subscribe("*", lambda e: received.append(e))
        self.bus.emit("anything")
        self.bus.emit("something_else")
        assert len(received) == 2

    def test_handler_exception_does_not_break_emission(self):
        def bad_handler(event):
            raise RuntimeError("boom")

        received = []
        self.bus.subscribe("ev", bad_handler)
        self.bus.subscribe("ev", lambda e: received.append(e))
        self.bus.emit("ev")
        # The second handler should still be called despite the first raising.
        assert len(received) == 1

    def test_event_counts(self):
        self.bus.emit("a")
        self.bus.emit("a")
        self.bus.emit("b")
        counts = self.bus.event_counts()
        assert counts["a"] == 2
        assert counts["b"] == 1

    def test_reset(self):
        self.bus.subscribe("x", lambda e: None)
        self.bus.emit("x")
        self.bus.reset()
        assert self.bus.history() == []
        assert self.bus.event_counts() == {}

    def test_event_has_timestamp(self):
        before = time.time()
        self.bus.emit("timed")
        after = time.time()
        ts = self.bus.history()[0].timestamp
        assert before <= ts <= after


# ===================================================================
# Dashboard (smoke tests — just verify no exceptions)
# ===================================================================

class TestDashboard:
    def test_print_trace_tree_no_traces(self, capsys):
        from observability.tracer import tracer
        tracer.reset()
        print_trace_tree()
        captured = capsys.readouterr()
        assert "no trace" in captured.out.lower()

    def test_print_dashboard_smoke(self, capsys):
        from observability.tracer import tracer as global_tracer
        from observability.metrics import metrics as global_metrics
        from observability.events import events as global_events

        global_tracer.reset()
        global_metrics.reset()
        global_events.reset()

        global_tracer.start_trace("test")
        global_tracer.end_trace()
        global_metrics.increment("test.counter")
        global_events.emit("test_event")

        print_dashboard()
        captured = capsys.readouterr()
        assert "OBSERVABILITY DASHBOARD" in captured.out
