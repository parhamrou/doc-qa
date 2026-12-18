"""Persistent Chroma store for embedded chunks."""

import dataclasses
import pathlib

import chromadb
from chromadb.config import Settings

from docqa.ingest.chunk import Chunk

COLLECTION_NAME = "chunks"
_SPACE = {"hnsw:space": "cosine"}


@dataclasses.dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk with its citation metadata and cosine distance."""

    source: str
    page: int
    index: int
    text: str
    distance: float


def _chunk_id(chunk: Chunk) -> str:
    return f"{chunk.source}:p{chunk.page}:c{chunk.index}"


def _to_results(response: dict) -> list[SearchResult]:
    return [
        SearchResult(
            source=metadata["source"],
            page=metadata["page"],
            index=metadata["index"],
            text=document,
            distance=float(distance),
        )
        for document, metadata, distance in zip(
            response["documents"][0],
            response["metadatas"][0],
            response["distances"][0],
            strict=True,
        )
    ]


class ChunkStore:
    """Thin wrapper around one persistent cosine-distance Chroma collection."""

    def __init__(self, path: pathlib.Path, collection_name: str = COLLECTION_NAME) -> None:
        self.path = path
        self._collection_name = collection_name
        settings = Settings(anonymized_telemetry=False)
        self._client = chromadb.PersistentClient(path=str(path), settings=settings)
        self._collection = self._client.get_or_create_collection(name=collection_name, metadata=_SPACE)

    def count(self) -> int:
        return int(self._collection.count())

    def reset(self) -> None:
        self._client.delete_collection(name=self._collection_name)
        self._collection = self._client.get_or_create_collection(name=self._collection_name, metadata=_SPACE)

    def all_chunks(self) -> list[Chunk]:
        """Returns every stored chunk in deterministic (source, page, index) order."""
        response = self._collection.get(include=["documents", "metadatas"])
        chunks = [
            Chunk(
                source=metadata["source"],
                page=int(metadata["page"]),
                index=int(metadata["index"]),
                text=document,
            )
            for document, metadata in zip(response["documents"], response["metadatas"], strict=True)
        ]
        return sorted(chunks, key=lambda chunk: (chunk.source, chunk.page, chunk.index))

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        self._collection.upsert(
            ids=[_chunk_id(chunk) for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[{"source": chunk.source, "page": chunk.page, "index": chunk.index} for chunk in chunks],
        )

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        source: str | None = None,
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive")
        where = {"source": source} if source is not None else None
        response = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return _to_results(response)
