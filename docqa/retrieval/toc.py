"""Detects table-of-contents pages so lexical retrieval ignores their repeated section codes."""

import collections.abc
import re

from docqa.ingest.chunk import Chunk

_DOT_LEADER = re.compile(r"\.{5,}")
_TRAILING_NUMBER = re.compile(r"\d+\s*$")


def is_toc_page(text: str) -> bool:
    """Returns True for pages dominated by dot-leader tables of contents or standalone TOC entries."""
    if len(_DOT_LEADER.findall(text)) >= 5:
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if "table of contents" not in text.lower() or len(lines) < 8:
        return False
    numbered = sum(1 for line in lines if _TRAILING_NUMBER.search(line))
    return numbered / len(lines) >= 0.5


def toc_page_keys(chunks: collections.abc.Sequence[Chunk]) -> set[tuple[str, int]]:
    """Collects `(source, page)` keys whose full page text looks like a table of contents."""
    texts: dict[tuple[str, int], str] = {}
    for chunk in chunks:
        key = (chunk.source, chunk.page)
        texts[key] = f"{texts.get(key, '')}\n{chunk.text}"
    return {key for key, text in texts.items() if is_toc_page(text)}


def exclude_toc_chunks(chunks: collections.abc.Sequence[Chunk]) -> list[Chunk]:
    """Returns chunks with every chunk from detected table-of-contents pages removed."""
    keys = toc_page_keys(chunks)
    return [chunk for chunk in chunks if (chunk.source, chunk.page) not in keys]
