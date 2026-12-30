"""Tests for Stage 3 text chunking."""

import hashlib

import pytest

from app.services import chunking


def test_short_text_becomes_one_normalized_chunk():
    chunks = chunking.split_text_into_chunks(
        "  Attendance   requirement is\n75 percent.  "
    )

    assert chunks == ["Attendance requirement is 75 percent."]


@pytest.mark.parametrize("text", ["", "   ", "\n\t\n"])
def test_text_without_words_returns_no_chunks(text):
    assert chunking.split_text_into_chunks(text) == []


@pytest.mark.parametrize(
    "chunk_size, overlap",
    [(0, 0), (-10, 0), (100, -1), (100, 100), (100, 150)],
)
def test_invalid_chunk_settings_are_rejected(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunking.split_text_into_chunks("Some text.", chunk_size, overlap)


def test_long_text_respects_size_and_shares_overlap():
    sentences = [
        f"Sentence number {i} explains one college policy rule in detail."
        for i in range(1, 41)
    ]
    text = " ".join(sentences)

    chunks = chunking.split_text_into_chunks(text, chunk_size=220, overlap=50)

    assert len(chunks) > 3
    assert all(chunk and chunk == chunk.strip() for chunk in chunks)
    assert all(len(chunk) <= 220 for chunk in chunks)
    assert chunks[0].startswith("Sentence number 1 ")
    assert chunks[-1].endswith("in detail.")

    # Consecutive chunks overlap: the start of each next chunk appears at the
    # end of the previous chunk.
    for previous, current in zip(chunks, chunks[1:]):
        assert current[:20] in previous

    # Every original sentence is fully contained in at least one chunk because
    # cuts prefer sentence boundaries.
    for sentence in sentences:
        assert any(sentence in chunk for chunk in chunks)


def test_chunk_boundaries_prefer_sentence_ends():
    text = " ".join(f"Rule {i} is simple and clear." for i in range(1, 30))

    chunks = chunking.split_text_into_chunks(text, chunk_size=200, overlap=40)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert all(chunk.endswith(".") for chunk in chunks)


def test_text_without_spaces_is_hard_cut_without_getting_stuck():
    chunks = chunking.split_text_into_chunks("a" * 500, chunk_size=200, overlap=40)

    assert [len(chunk) for chunk in chunks] == [200, 200, 100]


def test_chunk_pages_tracks_page_numbers_order_and_hashes():
    pages = [
        "First page has one short rule.",
        "",
        "Third page has another rule.",
        "Fourth page adds a final rule.",
    ]

    chunks = chunking.chunk_pages(pages)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.page_number for chunk in chunks] == [1, 3, 4]
    assert chunks[0].text == "First page has one short rule."
    for chunk in chunks:
        assert chunk.character_count == len(chunk.text)
        assert chunk.content_hash == hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    assert len({chunk.content_hash for chunk in chunks}) == len(chunks)


def test_long_page_produces_multiple_chunks_with_same_page_number():
    page = " ".join(f"Detail {i} about the college policy." for i in range(1, 30))

    chunks = chunking.chunk_pages([page], chunk_size=150, overlap=30)

    assert len(chunks) > 1
    assert {chunk.page_number for chunk in chunks} == {1}
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(len(chunk.text) <= 150 for chunk in chunks)
    assert all(chunk.text for chunk in chunks)
