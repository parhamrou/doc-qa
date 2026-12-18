"""Hybrid dense + BM25 retrieval with Reciprocal Rank Fusion and optional reranking."""

import collections.abc
import typing

from docqa.index import store
from docqa.retrieval import bm25, fusion, rerank
from docqa.retrieval.base import RetrievalHit


class DenseRetriever(typing.Protocol):
    """Interface of the existing dense Retriever used as the first ranking source."""

    def retrieve(self, question: str, k: int = 4, source: str | None = None) -> list[store.SearchResult]: ...


def dense_hits(results: collections.abc.Sequence[store.SearchResult]) -> list[RetrievalHit]:
    """Converts dense results to the comparable hit type; cosine similarity is the score."""
    return [
        RetrievalHit(
            source=result.source,
            page=result.page,
            index=result.index,
            text=result.text,
            score=1.0 - result.distance,
        )
        for result in results
    ]


class HybridRetriever:
    """Fetches dense and lexical candidates, fuses them with RRF and optionally reranks the fused top-N."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        lexical_retriever: bm25.BM25Retriever,
        reranker: rerank.CrossEncoderReranker | None = None,
        candidate_k: int = 50,
        rerank_candidates: int = 20,
        rrf_k: int = 60,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")
        if rerank_candidates <= 0:
            raise ValueError("rerank_candidates must be positive")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self._dense = dense_retriever
        self._lexical = lexical_retriever
        self._reranker = reranker
        self._candidate_k = candidate_k
        self._rerank_candidates = rerank_candidates
        self._rrf_k = rrf_k

    def search(self, question: str, k: int = 5) -> list[RetrievalHit]:
        """Returns the top `k` hits from dense + BM25 RRF, optionally reranked by a cross-encoder."""
        if k <= 0:
            raise ValueError("k must be positive")
        if not question.strip():
            raise ValueError("question must not be empty")
        fetch_k = max(self._candidate_k, k)
        dense = dense_hits(self._dense.retrieve(question, k=fetch_k))
        lexical = self._lexical.search(question, k=fetch_k)
        fused = fusion.reciprocal_rank_fusion([dense, lexical], k=self._rrf_k)
        if self._reranker is None:
            return fused[:k]
        rerank_limit = min(len(fused), max(self._rerank_candidates, k))
        return self._reranker.rerank(question, fused[:rerank_limit], top_k=k)
