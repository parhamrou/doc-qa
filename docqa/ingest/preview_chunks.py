"""Prints chunk statistics for a PDF: `python -m docqa.ingest.preview_chunks --pdf=paper.pdf`."""

import pathlib

import absl.app
import absl.flags
import absl.logging

from docqa import config
from docqa.ingest import chunk, extract

pdf = absl.flags.DEFINE_string(name="pdf", default=None, help="PDF file to chunk.")
chunk_size = absl.flags.DEFINE_integer(
    name="chunk_size", default=config.BEST_CHUNK_SIZE, help="Maximum tokens per chunk."
)
overlap = absl.flags.DEFINE_integer(
    name="overlap", default=config.BEST_OVERLAP, help="Tokens repeated from the previous chunk."
)
show = absl.flags.DEFINE_integer(name="show", default=3, help="Number of chunks to preview.")


def main(argv: list[str]) -> None:
    """Chunks `--pdf` and logs the token distribution plus a few chunk previews."""
    del argv  # Unused.
    if not pdf.value:
        raise absl.app.UsageError("--pdf is required")
    path = pathlib.Path(pdf.value)
    pages = extract.extract_pdf(path)
    chunks = chunk.chunk_pages(pages, chunk_size_tokens=chunk_size.value, overlap_tokens=overlap.value)
    if not chunks:
        absl.logging.info("%s: no chunks", path.name)
        return
    sizes = [chunk.count_tokens(c.text) for c in chunks]
    absl.logging.info(
        "%s: %d pages, %d chunks, tokens min=%d avg=%.0f max=%d",
        path.name,
        len(pages),
        len(chunks),
        min(sizes),
        sum(sizes) / len(sizes),
        max(sizes),
    )
    for c in chunks[: show.value]:
        preview = " ".join(c.text.split())[:140]
        absl.logging.info("%s p%d c%d (%d tokens): %s", c.source, c.page, c.index, chunk.count_tokens(c.text), preview)


if __name__ == "__main__":
    absl.app.run(main)
