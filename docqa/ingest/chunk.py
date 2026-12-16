"""Splits extracted PDF pages into overlapping chunks that keep their citation metadata."""

import collections.abc
import dataclasses
import re

import tiktoken

from docqa.ingest.extract import Page

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_ENCODING: tiktoken.Encoding | None = None


@dataclasses.dataclass(frozen=True)
class Chunk:
    """A passage to embed and retrieve, still tied to its source file and page."""

    source: str
    page: int
    index: int
    text: str


def count_tokens(text: str) -> int:
    """Counts tokens with the cl100k_base encoding (swapped for the embedding tokenizer in Step 3)."""
    global _ENCODING
    if _ENCODING is None:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
    return len(_ENCODING.encode(text, disallowed_special=()))


def chunk_pages(
    pages: collections.abc.Iterable[Page],
    chunk_size_tokens: int = 500,
    overlap_tokens: int = 75,
    token_count: collections.abc.Callable[[str], int] = count_tokens,
) -> list[Chunk]:
    """Splits each page into sentence-aware chunks of at most `chunk_size_tokens`, with word overlap."""
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must not be negative")
    if overlap_tokens >= chunk_size_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_size_tokens")
    chunks: list[Chunk] = []
    for page in pages:
        chunks.extend(_page_chunks(page, chunk_size_tokens, overlap_tokens, token_count))
    return chunks


def _page_chunks(
    page: Page,
    chunk_size_tokens: int,
    overlap_tokens: int,
    token_count: collections.abc.Callable[[str], int],
) -> list[Chunk]:
    atoms = _atoms(page.text, chunk_size_tokens, token_count)
    chunks: list[Chunk] = []
    start = 0
    prefix = ""
    while start < len(atoms):
        first_new = start
        while start < len(atoms) and token_count(_join(prefix, atoms[first_new : start + 1])) <= chunk_size_tokens:
            start += 1
        if start == first_new:
            # The carried overlap left no room for the next atom; drop overlap words from the front until it fits.
            prefix_words = prefix.split()
            while prefix_words and token_count(_join(" ".join(prefix_words), [atoms[start]])) > chunk_size_tokens:
                prefix_words.pop(0)
            prefix = " ".join(prefix_words)
            if token_count(_join(prefix, [atoms[start]])) > chunk_size_tokens:
                raise AssertionError("An atom exceeds chunk_size_tokens after long-sentence splitting.")
            start += 1
        text = _join(prefix, atoms[first_new:start])
        chunks.append(Chunk(source=page.source, page=page.page, index=len(chunks), text=text))
        prefix = _overlap_text(text, overlap_tokens, token_count)
    return chunks


def _atoms(text: str, chunk_size_tokens: int, token_count: collections.abc.Callable[[str], int]) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    sentences = [sentence for sentence in _SENTENCE_END.split(normalized) if sentence]
    atoms: list[str] = []
    for sentence in sentences:
        atoms.extend(_split_long(sentence, chunk_size_tokens, token_count))
    return atoms


def _split_long(text: str, max_tokens: int, token_count: collections.abc.Callable[[str], int]) -> list[str]:
    if token_count(text) <= max_tokens:
        return [text]
    pieces: list[str] = []
    current: list[str] = []
    for word in text.split():
        candidate = " ".join([*current, word])
        if token_count(candidate) <= max_tokens:
            current.append(word)
            continue
        if current:
            pieces.append(" ".join(current))
            current = []
        if token_count(word) <= max_tokens:
            current = [word]
        else:
            # A single whitespace-free string longer than the cap: cut it by character.
            piece = ""
            for character in word:
                if token_count(piece + character) <= max_tokens:
                    piece += character
                else:
                    if piece:
                        pieces.append(piece)
                    piece = character
            if piece:
                current = [piece]
    if current:
        pieces.append(" ".join(current))
    return pieces


def _overlap_text(
    text: str,
    overlap_tokens: int,
    token_count: collections.abc.Callable[[str], int],
) -> str:
    if overlap_tokens == 0:
        return ""
    words = text.split()
    start = len(words)
    while start > 0:
        candidate = " ".join(words[start - 1 :])
        if token_count(candidate) > overlap_tokens:
            break
        start -= 1
    return " ".join(words[start:])


def _join(prefix: str, atoms: list[str]) -> str:
    return " ".join(part for part in [prefix, *atoms] if part)
