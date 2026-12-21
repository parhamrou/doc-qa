import absl.testing.absltest

from docqa.ingest.chunk import Chunk
from docqa.retrieval import bm25


class TokenizeTest(absl.testing.absltest.TestCase):
    def test_keeps_section_and_document_numbers_as_single_tokens(self) -> None:
        self.assertEqual(
            bm25.tokenize("GOVERN 1.4 and NIST AI 600-1, MEASURE 2.5!"),
            ["govern", "1.4", "and", "nist", "ai", "600-1", "measure", "2.5"],
        )


class BM25RetrieverTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            Chunk(source="a.pdf", page=1, index=0, text="The GOVERN function is cross-cutting."),
            Chunk(source="a.pdf", page=2, index=0, text="GOVERN 1.4 specifies policies and procedures."),
            Chunk(source="b.pdf", page=5, index=1, text="MEASURE 2.5 covers validity and reliability."),
        ]
        self.retriever = bm25.BM25Retriever(self.chunks)

    def test_ranks_exact_section_code_first(self) -> None:
        hits = self.retriever.retrieve("What does GOVERN 1.4 say?", k=2)

        self.assertTrue(hits)
        self.assertEqual((hits[0].source, hits[0].page), ("a.pdf", 2))
        self.assertGreater(hits[0].score, 0.0)
        self.assertGreaterEqual(hits[0].score, hits[1].score)

    def test_respects_k_and_returns_no_zero_score_hits(self) -> None:
        self.assertLen(self.retriever.retrieve("MEASURE 2.5", k=1), 1)
        self.assertEqual(self.retriever.retrieve("nonexistent vocabulary term", k=5), [])

    def test_source_filter_skips_other_sources(self) -> None:
        self.assertEqual(self.retriever.retrieve("MEASURE 2.5", k=5, source="a.pdf"), [])
        hits = self.retriever.retrieve("GOVERN 1.4", k=5, source="a.pdf")
        self.assertTrue(hits)
        self.assertEqual({hit.source for hit in hits}, {"a.pdf"})

    def test_excludes_toc_pages_by_default_and_can_include_them(self) -> None:
        toc_chunk = Chunk(
            source="toc.pdf",
            page=2,
            index=0,
            text="\n".join(f"GOVERN 1.{index} ....... {index}" for index in range(1, 6)),
        )
        content = Chunk(source="a.pdf", page=1, index=0, text="Policies and procedures are documented.")
        filler = [
            Chunk(source="b.pdf", page=1, index=0, text="Unrelated statement one."),
            Chunk(source="c.pdf", page=1, index=0, text="Unrelated statement two."),
        ]

        self.assertEqual(bm25.BM25Retriever([content, *filler, toc_chunk]).retrieve("GOVERN 1.4", k=5), [])
        included = bm25.BM25Retriever([content, *filler, toc_chunk], exclude_toc=False).retrieve("GOVERN 1.4", k=5)
        self.assertEqual([hit.source for hit in included], ["toc.pdf"])

    def test_empty_corpus_and_invalid_arguments(self) -> None:
        self.assertEqual(bm25.BM25Retriever([]).retrieve("anything", k=3), [])
        with self.assertRaises(ValueError):
            self.retriever.retrieve("   ", k=3)
        with self.assertRaises(ValueError):
            self.retriever.retrieve("anything", k=0)


if __name__ == "__main__":
    absl.testing.absltest.main()
