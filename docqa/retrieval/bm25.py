"""Lexical BM25 retrieval over the stored chunks."""

import collections.abc
import re

from rank_bm25 import BM25Okapi

from docqa.ingest.chunk import Chunk
from docqa.retrieval.base import RetrievalHit

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercases text and keeps section/version numbers like `2.5` or `600-1` as single tokens."""
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    """Ranks the chunks with BM25Okapi over lowercase word and number tokens."""

    def __init__(self, chunks: collections.abc.Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        tokenized = [tokenize(chunk.text) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized) if any(tokenized) else None

    def retrieve(self, question: str, k: int = 5, source: str | None = None) -> list[RetrievalHit]:
        """Returns up to `k` positive-score chunks ordered by descending BM25 score."""
        if k <= 0:
            raise ValueError("k must be positive")
        if not question.strip():
            raise ValueError("question must not be empty")
        terms = tokenize(question)
        if not terms or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(terms)
        ranked_indexes = sorted(range(len(self._chunks)), key=lambda index: float(scores[index]), reverse=True)
        hits: list[RetrievalHit] = []
        for index in ranked_indexes:
            score = float(scores[index])
            if score <= 0.0:
                break
            chunk = self._chunks[index]
            if source is not None and chunk.source != source:
                continue
            hits.append(
                RetrievalHit(
                    source=chunk.source,
                    page=chunk.page,
                    index=chunk.index,
                    text=chunk.text,
                    score=score,
                )
            )
            if len(hits) == k:
                break
        return hits
