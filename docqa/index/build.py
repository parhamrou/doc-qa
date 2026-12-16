"""Builds the persistent Chroma index from corpus PDFs: `python -m docqa.index.build`."""

import pathlib
import time

import absl.app
import absl.flags
import absl.logging

from docqa import config
from docqa.index import builder, embedder

corpus_dir = absl.flags.DEFINE_string(name="corpus_dir", default="data/corpus", help="Directory with corpus PDFs.")
chroma_dir = absl.flags.DEFINE_string(
    name="chroma_dir", default="data/chroma", help="Directory for the persistent index."
)
model = absl.flags.DEFINE_string(name="model", default=embedder.MODEL_NAME, help="Sentence-transformers model name.")
chunk_size = absl.flags.DEFINE_integer(
    name="chunk_size", default=config.BEST_CHUNK_SIZE, help="Maximum tokens per chunk."
)
overlap = absl.flags.DEFINE_integer(
    name="overlap", default=config.BEST_OVERLAP, help="Tokens repeated from the previous chunk."
)
batch_size = absl.flags.DEFINE_integer(name="batch_size", default=32, help="Chunks embedded per batch.")


def main(argv: list[str]) -> None:
    """Builds the index from the flags and logs the chunk count and elapsed build time."""
    del argv  # Unused.
    started = time.perf_counter()
    text_embedder = embedder.Embedder(model.value)
    chunks = builder.build_index(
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
