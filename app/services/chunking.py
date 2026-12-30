"""Split extracted PDF page text into overlapping chunks.

Chunking happens page by page: a chunk never contains text from two pages.
That keeps the page number of every chunk exact, which later stages need for
source references and for matching answers to the chunks they came from.
"""

import hashlib
import re
from dataclasses import dataclass

# A chunk is at most 800 characters. Consecutive chunks share about 120
# characters so a sentence cut at one boundary still appears in the next chunk.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# A sentence end is a ".", "!" or "?" followed by whitespace.
_SENTENCE_END = re.compile(r"[.!?](?=\s)")


@dataclass(frozen=True)
class TextChunk:
    """One chunk of text together with the metadata stored in SQLite."""

    chunk_index: int
    page_number: int
    text: str
    character_count: int
    content_hash: str


def _normalize_text(text: str) -> str:
    """Collapse all whitespace runs to single spaces so lengths are predictable."""
    return " ".join(text.split())


def _find_chunk_end(text: str, start: int, max_end: int, chunk_size: int) -> int:
    """Pick a natural end position that is not greater than ``max_end``.

    The end prefers a sentence boundary in the second half of the window.
    If there is no sentence boundary, it falls back to the last space, and
    finally to a hard cut at ``max_end`` when the text has no spaces at all.
    """
    search_start = start + chunk_size // 2

    # Include one extra character so a sentence end right at max_end can be
    # detected by the whitespace look-ahead in _SENTENCE_END.
    segment = text[search_start : max_end + 1]
    last_sentence_end = -1
    for match in _SENTENCE_END.finditer(segment):
        candidate = search_start + match.start() + 1
        if candidate <= max_end:
            last_sentence_end = candidate
    if last_sentence_end > start:
        return last_sentence_end

    last_space = text.rfind(" ", start, max_end)
    if last_space > start:
        return last_space

    return max_end


def split_text_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split one page's text into chunks of at most ``chunk_size`` characters.

    ``overlap`` is the number of characters shared between consecutive chunks.
    Chunks are cut at sentence or word boundaries when possible, so a word is
    not split in half. A word longer than the whole window is the only case
    where a hard cut is used.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive number of characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size.")

    normalized = _normalize_text(text)
    if not normalized:
        return []

    length = len(normalized)
    chunks: list[str] = []
    start = 0

    while start < length:
        max_end = min(start + chunk_size, length)

        if max_end < length:
            end = _find_chunk_end(normalized, start, max_end, chunk_size)
        else:
            end = length

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break

        # Step back by the overlap, but always move forward.
        next_start = max(end - overlap, start + 1)

        # If the overlap position falls inside a word, move to the next word
        # instead of starting a chunk with half a word.
        if next_start > 0 and normalized[next_start - 1] != " ":
            next_space = normalized.find(" ", next_start, end)
            next_start = next_space + 1 if next_space != -1 else end

        while next_start < end and normalized[next_start] == " ":
            next_start += 1

        # Safety net: never loop forever on unusual input.
        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def chunk_pages(
    page_texts: list[str],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[TextChunk]:
    """Turn extracted page texts into numbered chunks with metadata.

    ``chunk_index`` counts chunks across the whole document starting at 0.
    ``page_number`` is 1-based, matching how people count PDF pages.
    Pages with no extractable text simply produce no chunks.
    """
    chunks: list[TextChunk] = []

    for page_number, page_text in enumerate(page_texts, start=1):
        for text in split_text_into_chunks(page_text, chunk_size, overlap):
            chunks.append(
                TextChunk(
                    chunk_index=len(chunks),
                    page_number=page_number,
                    text=text,
                    character_count=len(text),
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                )
            )

    return chunks
