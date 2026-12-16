"""Extracts text and citation metadata from PDF pages.

Metadata is what makes citations possible later: every piece of text keeps the source file name and the 1-based page
number it came from.
"""

import dataclasses
import pathlib

import pymupdf


@dataclasses.dataclass(frozen=True)
class Page:
    """Text of one PDF page plus the metadata a citation needs."""

    source: str
    page: int
    text: str


def extract_pdf(path: pathlib.Path) -> list[Page]:
    """Returns every page in order; a page without a text layer comes back with empty text."""
    with pymupdf.open(path) as document:
        return [
            Page(source=path.name, page=number, text=page.get_text("text").strip())
            for number, page in enumerate(document, start=1)
        ]
