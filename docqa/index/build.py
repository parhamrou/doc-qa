"""Builds the persistent Chroma index from corpus PDFs: `python -m docqa.index.build`."""

import json
import pathlib
import time

import absl.app
import absl.flags
import absl.logging

from docqa.index import embedder, store
from docqa.ingest import chunk, extract

corpus_dir = absl.flags.DEFINE_string(name="corpus_dir", default="data/corpus", help="Directory with corpus PDFs.")
chroma_dir = absl.flags.DEFINE_string(
    name="chroma_dir", default="data/chroma", help="Directory for the persistent index."
)
model = absl.flags.DEFINE_string(name="model", default=embedder.MODEL_NAME, help="Sentence-transformers model name.")
chunk_size = absl.flags.DEFINE_integer(name="chunk_size", default=500, help="Maximum tokens per chunk.")
overlap = absl.flags.DEFINE_integer(name="overlap", default=75, help="Tokens repeated from the previous chunk.")
batch_size = absl.flags.DEFINE_integer(name="batch_size", default=32, help="Chunks embedded per batch.")


def _load_pages(directory: pathlib.Path) -> list[extract.Page]:
    paths = sorted(directory.glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"No PDF files found in {directory}")
    pages: list[extract.Page] = []
    for path in paths:
        pages.extend(extract.extract_pdf(path))
    return pages


def _write_config(directory: pathlib.Path, config: dict[str, int | str]) -> None:
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def build_index(
    source_dir: pathlib.Path,
    index_dir: pathlib.Path,
    text_embedder: embedder.SupportsEmbedding,
    chunk_size_tokens: int = 500,
    overlap_tokens: int = 75,
    batch_size_chunks: int = 32,
) -> list[chunk.Chunk]:
    """Extracts, chunks with the embedding tokenizer, embeds in batches and rebuilds the index from scratch."""
    if chunk_size_tokens > text_embedder.max_tokens:
        raise ValueError(
            f"chunk_size_tokens={chunk_size_tokens} exceeds {text_embedder.model_name} limit of "
            f"{text_embedder.max_tokens} tokens"
        )
    if batch_size_chunks <= 0:
        raise ValueError("batch_size_chunks must be positive")
    pages = _load_pages(source_dir)
    chunks = chunk.chunk_pages(
        pages,
        chunk_size_tokens=chunk_size_tokens,
        overlap_tokens=overlap_tokens,
        token_count=text_embedder.count_tokens,
    )
    if not chunks:
        raise ValueError("No chunks extracted from the corpus")
    chunk_store = store.ChunkStore(index_dir)
    chunk_store.reset()
    for start in range(0, len(chunks), batch_size_chunks):
        batch = chunks[start : start + batch_size_chunks]
        chunk_store.add(batch, text_embedder.embed_texts([c.text for c in batch]))
    index_dir.mkdir(parents=True, exist_ok=True)
    _write_config(
        index_dir,
        {
            "embedding_model": text_embedder.model_name,
            "dimension": text_embedder.dimension,
            "chunk_size_tokens": chunk_size_tokens,
            "overlap_tokens": overlap_tokens,
            "pages": len(pages),
            "chunks": len(chunks),
        },
    )
    return chunks


def main(argv: list[str]) -> None:
    """Builds the index from the flags and logs the chunk count and elapsed build time."""
    del argv  # Unused.
    started = time.perf_counter()
    text_embedder = embedder.Embedder(model.value)
    chunks = build_index(
        pathlib.Path(corpus_dir.value),
        pathlib.Path(chroma_dir.value),
        text_embedder,
        chunk_size_tokens=chunk_size.value,
        overlap_tokens=overlap.value,
        batch_size_chunks=batch_size.value,
    )
    absl.logging.info(
        "Indexed %d chunks from %s into %s with %s in %.1fs",
        len(chunks),
        corpus_dir.value,
        chroma_dir.value,
        text_embedder.model_name,
        time.perf_counter() - started,
    )


if __name__ == "__main__":
    absl.app.run(main)
