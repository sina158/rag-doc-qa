from app.chunking import chunk_text


def test_splits_on_paragraphs():
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird one."
    chunks = chunk_text(text, source="doc.md", max_chars=30, overlap_chars=0)
    assert len(chunks) == 3
    assert chunks[0].text == "First paragraph here."
    assert all(c.source == "doc.md" for c in chunks)
    assert [c.index for c in chunks] == [0, 1, 2]


def test_packs_paragraphs_up_to_budget():
    text = "aaa\n\nbbb\n\nccc"
    # All three short paragraphs fit within a generous budget -> one chunk.
    chunks = chunk_text(text, source="doc.md", max_chars=800, overlap_chars=0)
    assert len(chunks) == 1
    assert "aaa" in chunks[0].text and "ccc" in chunks[0].text


def test_overlap_prepended_between_chunks():
    text = "First paragraph.\n\nSecond paragraph."
    chunks = chunk_text(text, source="d", max_chars=20, overlap_chars=6)
    assert len(chunks) == 2
    # The second chunk carries a tail of the first chunk.
    assert chunks[1].text.startswith(chunks[0].text[-6:])


def test_oversized_paragraph_is_hard_split():
    long_para = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_text(long_para, source="d", max_chars=50, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 50 for c in chunks)


def test_empty_input_yields_no_chunks():
    assert chunk_text("   \n\n  ", source="d") == []


def test_invalid_overlap_rejected():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("x", source="d", max_chars=10, overlap_chars=10)
