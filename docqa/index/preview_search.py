"""Searches the local Chroma index with one question: `python -m docqa.index.preview_search --query="..."`."""

import pathlib

import absl.app
import absl.flags
import absl.logging

from docqa.index import embedder, store

query = absl.flags.DEFINE_string(name="query", default=None, help="Question to search with.")
k = absl.flags.DEFINE_integer(name="k", default=3, help="Number of chunks to return.")
chroma_dir = absl.flags.DEFINE_string(name="chroma_dir", default="data/chroma", help="Persistent index directory.")
model = absl.flags.DEFINE_string(name="model", default=embedder.MODEL_NAME, help="Sentence-transformers model name.")
source = absl.flags.DEFINE_string(name="source", default=None, help="Only search chunks from this source file.")


def main(argv: list[str]) -> None:
    """Embeds `--query`, searches the index and logs the top-k chunks with their distances."""
    del argv  # Unused.
    if not query.value:
        raise absl.app.UsageError("--query is required")
    text_embedder = embedder.Embedder(model.value)
    chunk_store = store.ChunkStore(pathlib.Path(chroma_dir.value))
    results = chunk_store.search(text_embedder.embed_query(query.value), k=k.value, source=source.value)
    if not results:
        absl.logging.info("No results.")
        return
    for result in results:
        preview = " ".join(result.text.split())[:160]
        absl.logging.info(
            "distance=%.3f  %s p%d c%d: %s",
            result.distance,
            result.source,
            result.page,
            result.index,
            preview,
        )


if __name__ == "__main__":
    absl.app.run(main)
