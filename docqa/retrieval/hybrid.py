"""Hybrid dense + BM25 retrieval with Reciprocal Rank Fusion and optional reranking."""

import dataclasses

from docqa.retrieval import base, bm25, fusion, rerank
from docqa.retrieval.base import RetrievalHit


class HybridRetriever:
    """Fetches dense and lexical candidates, fuses them with RRF and optionally reranks the fused top-N."""

    def __init__(
        self,
        dense_retriever: base.Retriever,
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

    def retrieve(self, question: str, k: int = 4, source: str | None = None) -> list[RetrievalHit]:
        """Returns the top `k` hits from dense + BM25 RRF, optionally reranked by a cross-encoder.

        Without a reranker the RRF ranking score saturates, so each hit carries the dense top-1 similarity as
        `gate_score` for the refusal gate. With a reranker its logit is both ranking score and gate confidence.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        if not question.strip():
            raise ValueError("question must not be empty")
        fetch_k = max(self._candidate_k, k)
        dense = self._dense.retrieve(question, k=fetch_k, source=source)
        lexical = self._lexical.retrieve(question, k=fetch_k, source=source)
        fused = fusion.reciprocal_rank_fusion([dense, lexical], k=self._rrf_k)
        if self._reranker is None:
            if not dense:
                return fused[:k]
            dense_confidence = dense[0].confidence
            return [dataclasses.replace(hit, gate_score=dense_confidence) for hit in fused[:k]]
        rerank_limit = min(len(fused), max(self._rerank_candidates, k))
        return self._reranker.rerank(question, fused[:rerank_limit], top_k=k)
