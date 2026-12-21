import absl.testing.absltest

from docqa.ingest.chunk import Chunk
from docqa.retrieval import toc


class TocTest(absl.testing.absltest.TestCase):
    def test_detects_dot_leader_toc_page(self) -> None:
        text = "MAP 2.2....... 71\nMAP 2.3....... 74\nMAP 3.1....... 77\nMAP 3.2....... 79\nMAP 3.3....... 80"

        self.assertTrue(toc.is_toc_page(text))

    def test_detects_line_numbered_table_of_contents_page(self) -> None:
        lines = ["Table of Contents"] + [f"Section {index} Overview {index}" for index in range(1, 10)]

        self.assertTrue(toc.is_toc_page("\n".join(lines)))

    def test_rejects_prose_and_short_section_lists(self) -> None:
        prose = "Risk tolerance refers to the organization's readiness to bear risk in order to achieve its objectives."
        short_list = "Table of Contents\nExecutive Summary 1\nPart 1 4\nPart 2 8"

        self.assertFalse(toc.is_toc_page(prose))
        self.assertFalse(toc.is_toc_page(short_list))

    def test_exclude_toc_chunks_removes_every_chunk_on_the_page(self) -> None:
        toc_text = "Table of Contents\n" + "\n".join(f"Entry {index} Topic {index}" for index in range(1, 12))
        chunks = [
            Chunk(source="a.pdf", page=1, index=0, text="Content page text."),
            Chunk(source="a.pdf", page=2, index=0, text=toc_text),
            Chunk(source="a.pdf", page=2, index=1, text="Entry 12 Topic 12"),
            Chunk(source="b.pdf", page=2, index=0, text="Another content page."),
        ]

        kept = toc.exclude_toc_chunks(chunks)

        self.assertEqual(
            [(chunk.source, chunk.page, chunk.index) for chunk in kept], [("a.pdf", 1, 0), ("b.pdf", 2, 0)]
        )


if __name__ == "__main__":
    absl.testing.absltest.main()
