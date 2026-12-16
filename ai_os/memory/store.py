from __future__ import annotations

import logging
import time
import uuid

import chromadb

from memory.base import BaseMemory
from observability.metrics import metrics
from observability.events import events

logger = logging.getLogger("memory")


class MemoryStore(BaseMemory):
    def __init__(self, persist_dir: str = None, collection_name: str = "ai_ecosystem"):
        if persist_dir:
            self.client = chromadb.PersistentClient(path=persist_dir)
            logger.info("Memory initialized with persistent storage: %s", persist_dir)
        else:
            self.client = chromadb.Client()
            logger.info("Memory initialized (in-memory, ephemeral)")

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "Collection '%s' ready (%d entries)",
            collection_name,
            self.collection.count(),
        )
        metrics.set_gauge("memory.entries", self.collection.count())

    def add(self, content: str, metadata: dict = None) -> str:
        entry_id = str(uuid.uuid4())
        meta = metadata or {}
        meta["timestamp"] = str(time.time())

        self.collection.add(
            ids=[entry_id],
            documents=[content],
            metadatas=[meta],
        )

        logger.info(
            "Stored memory [%s] type=%s (%d chars)",
            entry_id[:8],
            meta.get("type", "unknown"),
            len(content),
        )
        metrics.increment("memory.writes")
        metrics.set_gauge("memory.entries", self.collection.count())
        events.emit("memory_store", {
            "id": entry_id[:8],
            "type": meta.get("type", "unknown"),
            "chars": len(content),
        })
        return entry_id

    def search(self, query: str, n_results: int = 5) -> list[dict]:
        total = self.collection.count()
        if total == 0:
            return []

        n_results = min(n_results, total)

        with metrics.timer("memory.search.duration"):
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
            )

        entries = []
        for i in range(len(results["ids"][0])):
            entries.append(
                {
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1 - results["distances"][0][i],
                }
            )

        logger.info("Search for '%s' returned %d results", query[:50], len(entries))
        metrics.increment("memory.searches")
        events.emit("memory_search", {
            "query": query[:60],
            "results": len(entries),
        })
        return entries

    def get_recent(self, n: int = 10) -> list[dict]:
        total = self.collection.count()
        if total == 0:
            return []

        all_entries = self.collection.get(
            include=["documents", "metadatas"],
        )

        paired = list(
            zip(all_entries["ids"], all_entries["documents"], all_entries["metadatas"])
        )
        paired.sort(key=lambda x: float(x[2].get("timestamp", 0)), reverse=True)

        return [
            {"id": eid, "content": doc, "metadata": meta}
            for eid, doc, meta in paired[:n]
        ]

    def count(self) -> int:
        return self.collection.count()
