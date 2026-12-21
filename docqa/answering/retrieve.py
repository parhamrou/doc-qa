"""Dense and hybrid retrievers for answering questions over a stored chunk index."""

from docqa.index import embedder, store
from docqa.retrieval import base, bm25, hybrid, rerank
from docqa.retrieval.base import RetrievalHit

DENSE_MODE = "dense"
HYBRID_MODE = "hybrid"
HYBRID_RERANK_MODE = "hybrid_rerank"


def _distance_to_similarity(results: list[store.SearchResult]) -> list[RetrievalHit]:
    """Converts cosine-distance store results into higher-is-better similarity hits."""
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


class Retriever:
    """Wraps the query embedder and the vector store into one dense retrieval step."""

    def __init__(self, text_embedder: embedder.SupportsEmbedding, chunk_store: store.ChunkStore) -> None:
        self._embedder = text_embedder
        self._store = chunk_store

    def retrieve(self, question: str, k: int = 4, source: str | None = None) -> list[RetrievalHit]:
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        query_embedding = self._embedder.embed_query(cleaned)
        return _distance_to_similarity(self._store.search(query_embedding, k=k, source=source))


def create_retriever(
    mode: str,
    text_embedder: embedder.SupportsEmbedding,
    chunk_store: store.ChunkStore,
    reranker: rerank.CrossEncoderReranker | None = None,
) -> base.Retriever:
    """Builds the dense, hybrid RRF or hybrid + cross-encoder retriever for `mode`."""
    dense = Retriever(text_embedder, chunk_store)
    if mode == DENSE_MODE:
        return dense
    if mode not in (HYBRID_MODE, HYBRID_RERANK_MODE):
        allowed = f"{DENSE_MODE}, {HYBRID_MODE}, {HYBRID_RERANK_MODE}"
        raise ValueError(f"mode must be one of {allowed}, got {mode!r}")
    lexical = bm25.BM25Retriever(chunk_store.all_chunks())
    if mode == HYBRID_MODE:
        return hybrid.HybridRetriever(dense, lexical)
    active_reranker = reranker if reranker is not None else rerank.CrossEncoderReranker()
    return hybrid.HybridRetriever(dense, lexical, reranker=active_reranker)
