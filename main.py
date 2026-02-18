"""
FastAPI + Inngest RAG application.

Exposes two Inngest functions (ingest & query) and
lightweight REST endpoints for health, stats, and document deletion.
"""

import logging
import os
import uuid

import inngest
import inngest.fast_api
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from inngest.experimental import ai

from custom_types import RAGChunkAndSrc, RAGCollectionInfo, RAGSearchResult, RAGUpsertResult
from data_loader import embed_texts, load_and_chunk
from vector_db import QdrantStorage

load_dotenv()

# ── Configuration ───────────────────────────────────────────────────────
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

SYSTEM_PROMPT = (
    "You are a precise, helpful assistant. Answer the user's question "
    "using ONLY the provided context. If the context does not contain "
    "enough information, say so honestly. Keep answers clear and concise."
)

# ── Inngest client ──────────────────────────────────────────────────────
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)


# ── Inngest functions ───────────────────────────────────────────────────
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    """Load a document, chunk it, embed, and upsert into Qdrant."""

    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        vectors = embed_texts(chunks)
        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
            for i in range(len(chunks))
        ]
        payloads = [
            {"text": chunks[i], "source": source_id}
            for i in range(len(chunks))
        ]
        QdrantStorage().upsert(ids, vectors, payloads)
        return RAGUpsertResult(ingested=len(chunks), source_id=source_id)

    chunks_and_src = await ctx.step.run(
        "Load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc
    )
    ingested = await ctx.step.run(
        "Embed-and-Upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult
    )
    return ingested.model_dump()


@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf"),
)
async def rag_query_pdf(ctx: inngest.Context):
    """Embed a question, retrieve context from Qdrant, and answer via LLM."""

    def _search(question: str, top_k: int = 5) -> RAGSearchResult:
        query_vec = embed_texts([question])[0]
        store = QdrantStorage()
        found = store.search(query_vec, top_k)
        return RAGSearchResult(
            contexts=found["contexts"],
            sources=found["sources"],
            scores=found.get("scores", []),
        )

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    found = await ctx.step.run(
        "Embed-And-Search", lambda: _search(question, top_k), output_type=RAGSearchResult
    )

    context_block = "\n\n".join(f"- {c}" for c in found.contexts)
    user_content = (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely using the context above."
    )

    adapter = ai.openai.Adapter(
        auth_key=os.getenv("OPENAI_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        model=LLM_MODEL,
    )

    res = await ctx.step.ai.infer(
        "llm-answer",
        adapter=adapter,
        body={
            "max_tokens": LLM_MAX_TOKENS,
            "temperature": LLM_TEMPERATURE,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        },
    )

    answer = res["choices"][0]["message"]["content"].strip()
    return {
        "answer": answer,
        "sources": found.sources,
        "num_contexts": len(found.contexts),
        "model": LLM_MODEL,
    }


# ── FastAPI app ─────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Production App",
    description="PDF ingestion & question-answering powered by vector search and LLMs.",
    version="1.0.0",
)


@app.get("/health")
async def health_check():
    """Check API and Qdrant connectivity."""
    qdrant_ok = QdrantStorage().is_healthy()
    return {
        "status": "healthy" if qdrant_ok else "degraded",
        "qdrant": "connected" if qdrant_ok else "unreachable",
    }


@app.get("/stats")
async def collection_stats():
    """Return vector store statistics."""
    store = QdrantStorage()
    info = store.get_collection_info()
    return RAGCollectionInfo(**info).model_dump()


@app.post("/delete_source")
async def delete_source(source_id: str):
    """Remove all vectors belonging to a document source."""
    if not source_id:
        raise HTTPException(status_code=400, detail="source_id is required")
    store = QdrantStorage()
    deleted = store.delete_by_source(source_id)
    return {"deleted": deleted, "source_id": source_id}


# ── Inngest serve ───────────────────────────────────────────────────────
inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf])