"""Load .txt/.md files from a docs folder and build a retriever over them."""

from __future__ import annotations

from pathlib import Path

from app.chunking import Chunk, chunk_text
from app.retriever import TfidfRetriever

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown"}


def load_documents(docs_dir: str | Path) -> list[Chunk]:
    """Read and chunk every supported file under ``docs_dir`` (recursively).

    Files are read as UTF-8 with lenient error handling so a stray byte never
    crashes ingestion. Returns chunks in a stable order (sorted by relative
    path) so the index is reproducible across runs.
    """
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"docs directory not found: {root}")

    chunks: list[Chunk] = []
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        source = str(path.relative_to(root)).replace("\\", "/")
        chunks.extend(chunk_text(text, source=source))
    return chunks


def build_retriever(docs_dir: str | Path) -> TfidfRetriever:
    """Convenience: load documents and return a fitted :class:`TfidfRetriever`."""
    return TfidfRetriever().fit(load_documents(docs_dir))
