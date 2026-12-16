"""Wraps the local sentence-transformers embedding model."""

import collections.abc
import typing

from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
_BATCH_SIZE = 32


class SupportsEmbedding(typing.Protocol):
    """Interface that index building and querying need from an embedder."""

    model_name: str

    @property
    def max_tokens(self) -> int: ...

    @property
    def dimension(self) -> int: ...

    def count_tokens(self, text: str) -> int: ...

    def embed_texts(self, texts: collections.abc.Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Embedder:
    """Embeds chunks and queries with one local model and counts tokens with that model's tokenizer."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")

    @property
    def max_tokens(self) -> int:
        return int(self._model.max_seq_length)

    @property
    def dimension(self) -> int:
        return int(self._model.get_embedding_dimension())

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer.encode(text, add_special_tokens=False, verbose=False))

    def embed_texts(self, texts: collections.abc.Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=_BATCH_SIZE,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        # BGE v1.5 recommends this instruction for short query -> long passage retrieval; chunks get no instruction.
        return self.embed_texts([QUERY_INSTRUCTION + text])[0]
