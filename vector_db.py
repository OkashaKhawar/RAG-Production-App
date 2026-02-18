"""
Qdrant vector-store wrapper with singleton client,
batch upsert, score filtering, and document management.
"""

import logging
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

logger = logging.getLogger(__name__)

_UPSERT_BATCH = 100  # points per upsert call


class QdrantStorage:
    """Thin wrapper around a single Qdrant collection."""

    _instance: Optional["QdrantStorage"] = None

    def __new__(cls, url: str = "http://localhost:6333", collection: str = "docs", dim: int = 3072):
        """Singleton: reuse the same client across calls."""
        if cls._instance is None or cls._instance.collection != collection:
            inst = super().__new__(cls)
            inst._init(url, collection, dim)
            cls._instance = inst
        return cls._instance

    def _init(self, url: str, collection: str, dim: int) -> None:
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        self.dim = dim
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            logger.info("Created collection '%s' (dim=%d)", collection, dim)

    # ── Write operations ────────────────────────────────────────────────
    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        """Batch-upsert points into the collection."""
        points = [
            PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
            for i in range(len(ids))
        ]
        for start in range(0, len(points), _UPSERT_BATCH):
            batch = points[start : start + _UPSERT_BATCH]
            self.client.upsert(self.collection, points=batch)
        logger.info("Upserted %d points", len(points))

    def delete_by_source(self, source_id: str) -> int:
        """Delete all points that belong to a given source document."""
        # Count before delete for reporting
        count_before = self._count_by_source(source_id)
        self.client.delete(
            collection_name=self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source_id))]
            ),
        )
        logger.info("Deleted %d points for source '%s'", count_before, source_id)
        return count_before

    # ── Read operations ─────────────────────────────────────────────────
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        score_threshold: float = 0.3,
    ) -> dict:
        """
        Similarity search with optional score threshold filtering.

        Returns dict with keys: contexts, sources, scores.
        """
        result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k,
        )

        contexts: list[str] = []
        sources: set[str] = set()
        scores: list[float] = []

        for p in result.points:
            score = getattr(p, "score", 1.0)
            if score < score_threshold:
                continue
            payload = p.payload or {}
            text = payload.get("text")
            source = payload.get("source")
            if text:
                contexts.append(text)
                scores.append(round(score, 4))
            if source:
                sources.add(source)

        return {
            "contexts": contexts,
            "sources": list(sources),
            "scores": scores,
        }

    def list_sources(self) -> list[str]:
        """Return a deduplicated list of all source identifiers in the collection."""
        sources: set[str] = set()
        offset = None
        while True:
            result, next_offset = self.client.scroll(
                collection_name=self.collection,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in result:
                src = (p.payload or {}).get("source")
                if src:
                    sources.add(src)
            if next_offset is None:
                break
            offset = next_offset
        return sorted(sources)

    def get_collection_info(self) -> dict:
        """Return collection metadata: name, point count, sources, dimension."""
        info = self.client.get_collection(self.collection)
        return {
            "collection_name": self.collection,
            "total_points": info.points_count or 0,
            "sources": self.list_sources(),
            "vector_dimension": self.dim,
        }

    # ── Helpers ──────────────────────────────────────────────────────────
    def _count_by_source(self, source_id: str) -> int:
        count = self.client.count(
            collection_name=self.collection,
            count_filter=Filter(
                must=[FieldCondition(key="source", match=MatchValue(value=source_id))]
            ),
        )
        return count.count

    def is_healthy(self) -> bool:
        """Quick connectivity check."""
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False
