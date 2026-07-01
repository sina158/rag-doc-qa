import math

import pytest

from app.chunking import Chunk
from app.retriever import TfidfRetriever, tokenize


def make_chunks(texts):
    return [Chunk(text=t, source="doc.md", index=i) for i, t in enumerate(texts)]


CORPUS = [
    "The cat sat on the warm mat by the window.",
    "Dogs are loyal companions and love to play fetch.",
    "Neural networks learn representations from training data.",
    "TF-IDF scores documents by weighted keyword overlap.",
    "Cosine similarity measures the angle between two vectors.",
]


def test_tokenize_lowercases_and_drops_stopwords():
    tokens = tokenize("The Cat and the DOG")
    assert "the" not in tokens and "and" not in tokens
    assert "cat" in tokens and "dog" in tokens


def test_fit_builds_index_of_expected_size():
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    assert r.size == len(CORPUS)


def test_query_returns_most_relevant_chunk_first():
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    results = r.query("How does cosine similarity between vectors work?", top_k=3)
    assert results, "expected at least one result"
    assert "cosine similarity" in results[0].chunk.text.lower()


def test_query_respects_top_k():
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    results = r.query("data documents vectors keyword", top_k=2)
    assert len(results) <= 2


def test_scores_are_normalised_between_zero_and_one():
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    results = r.query("neural networks training data", top_k=5)
    for sc in results:
        assert 0.0 < sc.score <= 1.0 + 1e-9


def test_identical_text_scores_near_one():
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    results = r.query(CORPUS[3], top_k=1)
    assert results[0].chunk.text == CORPUS[3]
    assert math.isclose(results[0].score, 1.0, rel_tol=1e-6)


def test_zero_overlap_query_returns_no_results():
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    # A query whose only content words appear in no chunk.
    assert r.query("xylophone quibble zephyr", top_k=3) == []


def test_results_sorted_by_descending_score():
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    results = r.query("vectors similarity documents keyword data", top_k=5)
    scores = [sc.score for sc in results]
    assert scores == sorted(scores, reverse=True)


def test_empty_index_returns_empty():
    r = TfidfRetriever().fit([])
    assert r.size == 0
    assert r.query("anything", top_k=3) == []


def test_invalid_top_k_rejected():
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    with pytest.raises(ValueError):
        r.query("cat", top_k=0)


def test_rarer_term_outranks_common_term():
    # "neural" appears in one chunk (high IDF); "the" is a stopword.
    r = TfidfRetriever().fit(make_chunks(CORPUS))
    results = r.query("neural", top_k=1)
    assert "neural networks" in results[0].chunk.text.lower()
