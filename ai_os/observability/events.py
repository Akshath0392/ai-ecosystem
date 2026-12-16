from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger("events")


@dataclass
class Event:
    event_type: str
    timestamp: float
    data: dict = field(default_factory=dict)


class EventBus:
    def __init__(self):
        self.reset()

    def reset(self):
        self._handlers: dict[str, list[callable]] = defaultdict(list)
        self._history: list[Event] = []

    def subscribe(self, event_type: str, handler: callable):
        self._handlers[event_type].append(handler)

    def emit(self, event_type: str, data: dict = None):
        event = Event(
            event_type=event_type,
            timestamp=time.time(),
            data=data or {},
        )
        self._history.append(event)

        logger.debug("Event: %s %s", event_type, data)

        for handler in self._handlers.get(event_type, []):
            try:
                handler(event)
            except Exception:
                logger.error(
                    "Handler failed for event %s", event_type, exc_info=True
                )

        # Also fire wildcard handlers
        for handler in self._handlers.get("*", []):
            try:
                handler(event)
            except Exception:
                logger.error("Wildcard handler failed", exc_info=True)

    def history(self, event_type: str = None) -> list[Event]:
        if event_type:
            return [e for e in self._history if e.event_type == event_type]
        return list(self._history)

    def event_counts(self) -> dict[str, int]:
        counts = defaultdict(int)
        for e in self._history:
            counts[e.event_type] += 1
        return dict(counts)


# Global singleton
events = EventBus()
