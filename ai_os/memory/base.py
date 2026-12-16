from __future__ import annotations

from abc import ABC, abstractmethod


class BaseMemory(ABC):
    @abstractmethod
    def add(self, content: str, metadata: dict = None) -> str:
        """Store content with optional metadata. Returns the entry id."""
        pass

    @abstractmethod
    def search(self, query: str, n_results: int = 5) -> list[dict]:
        """Semantic search. Returns list of {id, content, metadata, score}."""
        pass

    @abstractmethod
    def get_recent(self, n: int = 10) -> list[dict]:
        """Get the N most recent entries."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored entries."""
        pass
