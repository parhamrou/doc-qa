"""Downloads the demo corpus PDFs into `data/corpus/`: `python scripts/fetch_corpus.py`."""

import pathlib
import urllib.request

import pymupdf

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_CORPUS_DIR = _ROOT / "data" / "corpus"
_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) doc-qa/0.1"}

# Official NIST publications (US Government works, public domain in the US).
DOCUMENTS = {
    "NIST.AI.100-1.pdf": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
    "NIST.AI.600-1.pdf": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
    "AI_RMF_Playbook.pdf": "https://airc.nist.gov/docs/AI_RMF_Playbook.pdf",
}


def fetch(name: str, url: str, directory: pathlib.Path) -> pathlib.Path:
    """Downloads one PDF if it is missing, checks the file signature and returns its path."""
    destination = directory / name
    if destination.exists():
        print(f"exists  {destination}")
        return destination
    request = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(request) as response:
        data = response.read()
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{url} did not return a PDF")
    destination.write_bytes(data)
    print(f"fetched {destination} ({len(data):,} bytes)")
    return destination


def main() -> None:
    _CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in DOCUMENTS.items():
        path = fetch(name, url, _CORPUS_DIR)
        with pymupdf.open(path) as document:
            print(f"        {document.page_count} pages")


if __name__ == "__main__":
    main()
