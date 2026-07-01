"""Split documents into overlapping, paragraph-aware chunks for indexing.

Chunking matters for RAG quality: chunks that are too large dilute the
TF-IDF signal and return irrelevant text alongside the answer, while chunks
that are too small lose the surrounding context a reader needs. We split on
paragraph boundaries first, then pack paragraphs greedily up to a target
character budget, carrying a small overlap so a sentence that straddles a
boundary is still retrievable from both chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text with provenance back to its source file."""

    text: str
    source: str
    index: int  # position of this chunk within its source document


_PARAGRAPH_RE = re.compile(r"\n\s*\n")


def _split_paragraphs(text: str) -> list[str]:
    parts = _PARAGRAPH_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    source: str,
    *,
    max_chars: int = 800,
    overlap_chars: int = 120,
) -> list[Chunk]:
    """Break ``text`` into a list of :class:`Chunk` objects.

    Args:
        text: The raw document text.
        source: Identifier (usually the file name) recorded on each chunk.
        max_chars: Soft upper bound on chunk size, in characters.
        overlap_chars: Number of trailing characters from the previous chunk to
            prepend to the next one, preserving cross-boundary context.

    Returns:
        Chunks in document order. A single paragraph longer than ``max_chars``
        is hard-split so no chunk grossly exceeds the budget.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be in [0, max_chars)")

    paragraphs = _split_paragraphs(text)
    chunks: list[str] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            chunks.append(buffer.strip())
        buffer = ""

    for para in paragraphs:
        # A single oversized paragraph is hard-split on whitespace.
        if len(para) > max_chars:
            flush()
            for piece in _hard_split(para, max_chars):
                chunks.append(piece)
            continue

        if not buffer:
            buffer = para
        elif len(buffer) + 2 + len(para) <= max_chars:
            buffer = f"{buffer}\n\n{para}"
        else:
            flush()
            buffer = para

    flush()

    # Apply overlap by prepending a tail of the previous chunk.
    if overlap_chars and len(chunks) > 1:
        with_overlap: list[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap_chars:]
            with_overlap.append(f"{tail} {chunks[i]}")
        chunks = with_overlap

    return [Chunk(text=c, source=source, index=i) for i, c in enumerate(chunks)]


def _hard_split(text: str, max_chars: int) -> list[str]:
    words = text.split()
    pieces: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current = f"{current} {word}"
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces
