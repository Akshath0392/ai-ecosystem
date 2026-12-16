from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class TimerContext:
    collector: "MetricsCollector"
    name: str
    start: float = 0.0

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        duration = time.time() - self.start
        self.collector.record_duration(self.name, duration)


class MetricsCollector:
    def __init__(self):
        self.reset()

    def reset(self):
        self._counters: dict[str, int] = defaultdict(int)
        self._durations: dict[str, list[float]] = defaultdict(list)
        self._gauges: dict[str, float] = {}

    def increment(self, name: str, value: int = 1):
        self._counters[name] += value

    def record_duration(self, name: str, duration: float):
        self._durations[name].append(duration)

    def set_gauge(self, name: str, value: float):
        self._gauges[name] = value

    def timer(self, name: str) -> TimerContext:
        return TimerContext(collector=self, name=name)

    def get_counter(self, name: str) -> int:
        return self._counters.get(name, 0)

    def get_duration_stats(self, name: str) -> dict:
        values = self._durations.get(name, [])
        if not values:
            return {"count": 0, "total": 0, "avg": 0, "min": 0, "max": 0}
        return {
            "count": len(values),
            "total": sum(values),
            "avg": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }

    def summary(self) -> dict:
        return {
            "counters": dict(self._counters),
            "durations": {
                k: self.get_duration_stats(k) for k in self._durations
            },
            "gauges": dict(self._gauges),
        }

    def format_summary(self) -> str:
        lines = []

        if self._counters:
            lines.append("COUNTERS")
            for name, value in sorted(self._counters.items()):
                lines.append(f"  {name:<40} {value:>8}")

        if self._durations:
            lines.append("\nDURATIONS")
            lines.append(
                f"  {'name':<40} {'count':>6} {'total':>8} {'avg':>8} {'min':>8} {'max':>8}"
            )
            lines.append(f"  {'-'*40} {'-'*6} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
            for name in sorted(self._durations):
                s = self.get_duration_stats(name)
                lines.append(
                    f"  {name:<40} {s['count']:>6} "
                    f"{s['total']:>7.2f}s {s['avg']:>7.2f}s "
                    f"{s['min']:>7.2f}s {s['max']:>7.2f}s"
                )

        if self._gauges:
            lines.append("\nGAUGES")
            for name, value in sorted(self._gauges.items()):
                lines.append(f"  {name:<40} {value:>8.1f}")

        return "\n".join(lines)


# Global singleton
metrics = MetricsCollector()
