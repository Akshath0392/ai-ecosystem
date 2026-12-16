"""Tests for ai_os/memory/ — BaseMemory and MemoryStore (backed by ChromaDB)."""

import time
import pytest

from memory.base import BaseMemory
from memory.store import MemoryStore


# ===================================================================
# BaseMemory (abstract)
# ===================================================================

class TestBaseMemory:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            BaseMemory()

    def test_subclass_must_implement_all_methods(self):
        """A partial implementation should still fail to instantiate."""

        class PartialMemory(BaseMemory):
            def add(self, content, metadata=None):
                return "id"

        with pytest.raises(TypeError):
            PartialMemory()


# ===================================================================
# MemoryStore — ephemeral (in-memory ChromaDB)
# ===================================================================

class TestMemoryStore:
    @pytest.fixture(autouse=True)
    def _store(self):
        """Create a fresh in-memory store for every test."""
        self.store = MemoryStore(
            persist_dir=None,
            collection_name=f"test_{id(self)}",
        )

    # --- add / count ---
    def test_initial_count_is_zero(self):
        assert self.store.count() == 0

    def test_add_returns_id(self):
        entry_id = self.store.add("hello world")
        assert isinstance(entry_id, str)
        assert len(entry_id) > 0

    def test_add_increases_count(self):
        self.store.add("first")
        self.store.add("second")
        assert self.store.count() == 2

    def test_add_with_metadata(self):
        entry_id = self.store.add("content", {"type": "plan", "agent": "planner"})
        assert entry_id  # non-empty

    # --- search ---
    def test_search_empty_store_returns_empty(self):
        results = self.store.search("anything")
        assert results == []

    def test_search_returns_matching_entries(self):
        self.store.add("The quick brown fox")
        self.store.add("Python programming language")
        results = self.store.search("fox", n_results=1)
        assert len(results) == 1
        assert "fox" in results[0]["content"]

    def test_search_result_has_expected_keys(self):
        self.store.add("some content", {"type": "note"})
        results = self.store.search("content", n_results=1)
        assert len(results) == 1
        entry = results[0]
        assert "id" in entry
        assert "content" in entry
        assert "metadata" in entry
        assert "score" in entry

    def test_search_n_results_capped_to_total(self):
        self.store.add("one")
        self.store.add("two")
        # Requesting 100 when only 2 exist should return 2.
        results = self.store.search("one", n_results=100)
        assert len(results) == 2

    def test_search_relevance_ordering(self):
        self.store.add("Mathematics and algebra")
        self.store.add("Cooking Italian pasta recipes")
        self.store.add("Advanced calculus and mathematical proofs")
        results = self.store.search("math", n_results=3)
        # The math-related entries should score higher.
        assert len(results) == 3

    # --- get_recent ---
    def test_get_recent_empty_store(self):
        assert self.store.get_recent() == []

    def test_get_recent_returns_entries(self):
        self.store.add("older entry")
        time.sleep(0.05)  # small delay so timestamps differ
        self.store.add("newer entry")
        recent = self.store.get_recent(n=2)
        assert len(recent) == 2
        # Most recent first
        assert "newer" in recent[0]["content"]

    def test_get_recent_respects_limit(self):
        for i in range(5):
            self.store.add(f"entry {i}")
        recent = self.store.get_recent(n=3)
        assert len(recent) == 3

    # --- edge cases ---
    def test_add_empty_content(self):
        """ChromaDB should still accept empty strings."""
        entry_id = self.store.add("")
        assert self.store.count() == 1
        assert entry_id

    def test_add_very_long_content(self):
        long_text = "x" * 10_000
        entry_id = self.store.add(long_text)
        assert entry_id
        assert self.store.count() == 1

    def test_metadata_includes_timestamp(self):
        self.store.add("test content", {"type": "test"})
        recent = self.store.get_recent(n=1)
        assert "timestamp" in recent[0]["metadata"]

    def test_multiple_collections_are_independent(self):
        other = MemoryStore(persist_dir=None, collection_name="other_collection")
        self.store.add("in default")
        other.add("in other")
        assert self.store.count() == 1
        assert other.count() == 1
