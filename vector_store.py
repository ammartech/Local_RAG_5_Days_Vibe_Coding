"""
vector_store.py — ChromaDB wrapper for note storage and retrieval.

One class, one job: persist and search text chunks.

Resilience note: Chroma's default embedding function downloads a small
ONNX model from the internet on first use. If that download is blocked
(corporate firewall, offline machine, restricted sandbox), Chroma raises
instead of degrading — so every add/search call is wrapped to fail soft
rather than crash the request.
"""

import os
import uuid
import logging
import chromadb
import config

log = logging.getLogger("concierge.vector_store")


class NoteStore:
    """Manages a single ChromaDB collection for user notes."""

    def __init__(self):
        os.makedirs(config.RAG.persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(path=config.RAG.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=config.RAG.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedding_unavailable = False

    def add(self, text: str, metadata: dict | None = None) -> str:
        """Store a text chunk. Returns the generated ID, or '' on failure."""
        doc_id = str(uuid.uuid4())
        try:
            self._collection.add(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata or {}],
            )
            return doc_id
        except Exception as e:
            self._mark_unavailable(e)
            return ""

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        """Return the top-k most relevant notes for a query. Empty list on failure."""
        if self._embedding_unavailable:
            return []
        k = top_k or config.RAG.top_k
        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=k,
            )
        except Exception as e:
            self._mark_unavailable(e)
            return []
        items = []
        for i, doc in enumerate(results["documents"][0]):
            items.append({
                "id": results["ids"][0][i],
                "text": doc,
                "distance": results["distances"][0][i],
            })
        return items

    def delete(self, doc_id: str) -> None:
        """Remove a note by ID."""
        try:
            self._collection.delete(ids=[doc_id])
        except Exception as e:
            log.warning("Note delete failed for %s: %s", doc_id, e)

    def list_all(self) -> list[dict]:
        """Return every stored note (for UI listing). Does not require embeddings."""
        try:
            data = self._collection.get()
        except Exception as e:
            self._mark_unavailable(e)
            return []
        items = []
        for i, doc in enumerate(data["documents"]):
            items.append({
                "id": data["ids"][i],
                "text": doc,
                "metadata": data["metadatas"][i] if data["metadatas"] else {},
            })
        return items

    def count(self) -> int:
        """Return total number of stored notes."""
        try:
            return self._collection.count()
        except Exception as e:
            self._mark_unavailable(e)
            return 0

    def _mark_unavailable(self, error: Exception) -> None:
        """Flag embeddings as unavailable and log once, so repeat calls fail fast."""
        if not self._embedding_unavailable:
            log.warning(
                "Vector search unavailable (embedding model unreachable): %s. "
                "Notes will still be listed but semantic search is disabled "
                "until the model can be downloaded.",
                error,
            )
        self._embedding_unavailable = True
