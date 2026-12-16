"""Rebuilds the committed demo index from data/corpus using the chosen chunk size."""

from docqa import config
from docqa.index import builder, embedder


def main() -> None:
    source_dir = config.REPO_ROOT / "data" / "corpus"
    if not source_dir.exists():
        raise FileNotFoundError(f"Run `python scripts/fetch_corpus.py` first; missing {source_dir}")
    text_embedder = embedder.Embedder()
    chunks = builder.build_index(
        source_dir,
        config.DEMO_INDEX_DIR,
        text_embedder,
        chunk_size_tokens=config.BEST_CHUNK_SIZE,
        overlap_tokens=config.BEST_OVERLAP,
    )
    print(f"Built {config.DEMO_INDEX_DIR} with {len(chunks)} chunks (chunk_size={config.BEST_CHUNK_SIZE})")


if __name__ == "__main__":
    main()
