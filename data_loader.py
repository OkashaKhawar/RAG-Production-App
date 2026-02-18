"""
Document loading, chunking, and embedding utilities.

Supports PDF, TXT, and DOCX formats with batched embedding
calls and exponential-backoff retry logic.
"""

import logging
import os
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

logger = logging.getLogger(__name__)

# ── OpenAI / OpenRouter client ──────────────────────────────────────────
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

EMBED_MODEL = "openai/text-embedding-3-large"
EMBED_DIM = 3072
EMBED_BATCH_SIZE = 100  # max texts per API call

# ── Chunker ─────────────────────────────────────────────────────────────
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


# ── Loaders ─────────────────────────────────────────────────────────────
def _load_pdf(path: str) -> list[str]:
    """Load text pages from a PDF file."""
    docs = PDFReader().load_data(file=path)
    return [d.text for d in docs if getattr(d, "text", None)]


def _load_txt(path: str) -> list[str]:
    """Load a plain-text file as a single document."""
    return [Path(path).read_text(encoding="utf-8")]


def _load_docx(path: str) -> list[str]:
    """Load paragraphs from a DOCX file."""
    try:
        from docx import Document as DocxDocument
    except ImportError:
        raise ImportError(
            "python-docx is required for DOCX support. "
            "Install it with: pip install python-docx"
        )
    doc = DocxDocument(path)
    return [p.text for p in doc.paragraphs if p.text.strip()]


LOADERS: dict[str, Callable[[str], list[str]]] = {
    ".pdf": _load_pdf,
    ".txt": _load_txt,
    ".docx": _load_docx,
}

SUPPORTED_EXTENSIONS = list(LOADERS.keys())


# ── Public helpers ──────────────────────────────────────────────────────
def load_and_chunk(
    path: str,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> list[str]:
    """
    Load a document (PDF, TXT, or DOCX) and split it into chunks.

    Args:
        path: filesystem path to the document.
        progress_cb: optional ``(current, total)`` callback for progress.

    Returns:
        List of text chunks ready for embedding.

    Raises:
        FileNotFoundError: if the file doesn't exist.
        ValueError: if the file extension is unsupported.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ext = p.suffix.lower()
    loader = LOADERS.get(ext)
    if loader is None:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    logger.info("Loading %s (%s)", p.name, ext)
    texts = loader(str(p))

    chunks: list[str] = []
    for idx, t in enumerate(texts):
        chunks.extend(splitter.split_text(t))
        if progress_cb:
            progress_cb(idx + 1, len(texts))

    logger.info("Produced %d chunks from %s", len(chunks), p.name)
    return chunks


# Keep backward-compatible alias
load_and_chunk_pdf = load_and_chunk


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    reraise=True,
)
def _embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a single batch with retry."""
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in response.data]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of texts, automatically batching to stay within API limits.

    Returns:
        List of embedding vectors (each of length ``EMBED_DIM``).
    """
    if not texts:
        return []

    all_embeddings: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        logger.debug("Embedding batch %d–%d", start, start + len(batch))
        batch_embeddings = _embed_batch(batch)
        all_embeddings.extend(batch_embeddings)

    # Dimension safety check
    for i, e in enumerate(all_embeddings):
        if len(e) != EMBED_DIM:
            raise ValueError(
                f"Embedding {i} has dimension {len(e)}, expected {EMBED_DIM}"
            )

    return all_embeddings
