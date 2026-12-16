import pathlib

import absl.testing.absltest
import pymupdf

from docqa.ingest import extract


def _write_pdf(path: pathlib.Path, page_texts: list[str]) -> None:
    """Writes a PDF with one page per entry; an empty string makes a page without text."""
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.save(path)
    document.close()


class ExtractPdfTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = pathlib.Path(self.create_tempdir().full_path)

    def test_extracts_each_page_with_file_name_and_one_based_page_number(self) -> None:
        path = self.temp_dir / "report.pdf"
        _write_pdf(path, ["First page", "Second page"])

        pages = extract.extract_pdf(path)

        self.assertLen(pages, 2)
        self.assertEqual([page.source for page in pages], ["report.pdf", "report.pdf"])
        self.assertEqual([page.page for page in pages], [1, 2])
        self.assertEqual([page.text for page in pages], ["First page", "Second page"])

    def test_page_without_text_keeps_its_page_number(self) -> None:
        path = self.temp_dir / "scanned.pdf"
        _write_pdf(path, ["First page", "", "Third page"])

        pages = extract.extract_pdf(path)

        self.assertLen(pages, 3)
        self.assertEqual(pages[1].text, "")
        self.assertEqual(pages[1].page, 2)
        self.assertEqual(pages[2].text, "Third page")
        self.assertEqual(pages[2].page, 3)

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(pymupdf.FileNotFoundError):
            extract.extract_pdf(self.temp_dir / "missing.pdf")


if __name__ == "__main__":
    absl.testing.absltest.main()
