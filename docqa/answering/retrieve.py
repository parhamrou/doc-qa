"""Retrieves the top-k chunks for a question."""

from docqa.index import embedder, store


class Retriever:
    """Wraps the query embedder and the vector store into one retrieval step."""

    def __init__(self, text_embedder: embedder.SupportsEmbedding, chunk_store: store.ChunkStore) -> None:
        self._embedder = text_embedder
        self._store = chunk_store

    def retrieve(self, question: str, k: int = 4, source: str | None = None) -> list[store.SearchResult]:
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        query_embedding = self._embedder.embed_query(cleaned)
        return self._store.search(query_embedding, k=k, source=source)
