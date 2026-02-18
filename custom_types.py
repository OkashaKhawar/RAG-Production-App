"""Pydantic models for the RAG pipeline data types."""

from datetime import datetime, timezone
from typing import Optional

import pydantic


class RAGChunkAndSrc(pydantic.BaseModel):
    """Chunks extracted from a document with their source identifier."""

    chunks: list[str]
    source_id: Optional[str] = None
    total_tokens_estimate: int = 0


class RAGUpsertResult(pydantic.BaseModel):
    """Result of an upsert operation into the vector store."""

    ingested: int
    source_id: str = ""
    created_at: str = pydantic.Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RAGSearchResult(pydantic.BaseModel):
    """Result of a similarity search in the vector store."""

    contexts: list[str]
    sources: list[str]
    scores: list[float] = []


class RAGQueryResult(pydantic.BaseModel):
    """Final answer from the RAG pipeline with metadata."""

    answer: str
    sources: list[str]
    num_contexts: int
    model_used: str = ""


class RAGCollectionInfo(pydantic.BaseModel):
    """Metadata about the vector store collection."""

    collection_name: str
    total_points: int
    sources: list[str]
    vector_dimension: int = 0