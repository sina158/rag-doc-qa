"""A dependency-free TF-IDF retriever with cosine-similarity ranking.

This is the retrieval core of the RAG pipeline. It is implemented in pure
Python (standard library only) so the service installs light and runs
identically on any machine, with no native wheels (numpy/scipy/scikit-learn)
to compile or to be blocked by endpoint-security tooling.

The math is textbook TF-IDF:

    tf(t, d)   = count of term t in doc d
    idf(t)     = ln((1 + N) / (1 + df(t))) + 1      # smoothed, always > 0
    weight     = tf * idf
    score(q,d) = cosine( vec(q), vec(d) )           # L2-normalised dot product

For the corpus sizes a docs/ folder holds (hundreds to low thousands of
chunks) this is instant. To scale to large corpora, swap this class for a
vector store fronted by sentence-transformers embeddings (see README) — the
:class:`TfidfRetriever` interface (``fit`` / ``query``) is the seam to do it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from app.chunking import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A small, generic English stop-word list. Removing these focuses the cosine
# score on content-bearing terms rather than filler words shared by every doc.
_STOP_WORDS = frozenset(
    """
    a an and are as at be by for from has have he in is it its of on
    that the to was were will with or this these those which you your
    i we they them their our but not can if then than so such about
    into over under up down out only own same very more most some any
    each other all no nor do does did done being been am also
    """.split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case, split on non-alphanumerics, and drop stop words."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP_WORDS]


@dataclass
class ScoredChunk:
    """A chunk paired with its similarity to a query (``0.0``–``1.0``)."""

    chunk: Chunk
    score: float


class TfidfRetriever:
    """In-memory TF-IDF index over a list of :class:`Chunk` objects."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._idf: dict[str, float] = {}
        # Per-chunk L2-normalised sparse tf-idf vectors: term -> weight.
        self._vectors: list[dict[str, float]] = []

    @property
    def size(self) -> int:
        """Number of indexed chunks."""
        return len(self._chunks)

    def fit(self, chunks: list[Chunk]) -> "TfidfRetriever":
        """Build the index from ``chunks``. Returns ``self`` for chaining."""
        self._chunks = list(chunks)
        n = len(self._chunks)
        self._idf = {}
        self._vectors = []

        if n == 0:
            return self

        # Document frequency: in how many chunks does each term appear?
        doc_freq: Counter[str] = Counter()
        tokenized: list[list[str]] = []
        for chunk in self._chunks:
            tokens = tokenize(chunk.text)
            tokenized.append(tokens)
            for term in set(tokens):
                doc_freq[term] += 1

        # Smoothed IDF: guaranteed positive, avoids divide-by-zero.
        self._idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0 for term, df in doc_freq.items()
        }

        for tokens in tokenized:
            self._vectors.append(self._vectorize(tokens))

        return self

    def query(self, text: str, top_k: int = 3) -> list[ScoredChunk]:
        """Return the ``top_k`` chunks most similar to ``text``.

        Chunks with zero overlap (score ``0.0``) are excluded. Results are
        sorted by descending score; ties break by document order for
        determinism.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self._vectors:
            return []

        q_vec = self._vectorize(tokenize(text))
        if not q_vec:
            return []

        scored: list[ScoredChunk] = []
        for chunk, vec in zip(self._chunks, self._vectors):
            score = _cosine(q_vec, vec)
            if score > 0.0:
                scored.append(ScoredChunk(chunk=chunk, score=score))

        scored.sort(key=lambda s: (-s.score, s.chunk.source, s.chunk.index))
        return scored[:top_k]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        """Turn a token list into an L2-normalised sparse tf-idf vector."""
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec = {
            term: count * self._idf[term]
            for term, count in counts.items()
            if term in self._idf
        }
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm == 0.0:
            return {}
        return {term: w / norm for term, w in vec.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Dot product of two already-L2-normalised sparse vectors."""
    # Iterate over the smaller vector for efficiency.
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(term, 0.0) for term, weight in a.items())
