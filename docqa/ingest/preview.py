"""Prints the pages extracted from a PDF: `python -m docqa.ingest.preview --pdf=paper.pdf`."""

import pathlib

import absl.app
import absl.flags
import absl.logging

from docqa.ingest import extract

pdf = absl.flags.DEFINE_string(name="pdf", default=None, help="PDF file to extract.")
max_chars = absl.flags.DEFINE_integer(name="max_chars", default=200, help="Characters of page text to preview.")


def main(argv: list[str]) -> None:
    """Extracts `--pdf` and logs a one-line preview per page."""
    del argv  # Unused.
    if not pdf.value:
        raise absl.app.UsageError("--pdf is required")
    path = pathlib.Path(pdf.value)
    pages = extract.extract_pdf(path)
    empty = sum(not page.text for page in pages)
    absl.logging.info("%s: %d pages, %d without a text layer", path.name, len(pages), empty)
    for page in pages:
        preview = " ".join(page.text.split())[: max_chars.value] or "(no text)"
        absl.logging.info("page %d (%d chars): %s", page.page, len(page.text), preview)


if __name__ == "__main__":
    absl.app.run(main)
