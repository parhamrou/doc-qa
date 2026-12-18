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
        hits = self.retriever.search("What does GOVERN 1.4 say?", k=2)

        self.assertTrue(hits)
        self.assertEqual((hits[0].source, hits[0].page), ("a.pdf", 2))
        self.assertGreater(hits[0].score, 0.0)
        self.assertGreaterEqual(hits[0].score, hits[1].score)

    def test_respects_k_and_returns_no_zero_score_hits(self) -> None:
        self.assertLen(self.retriever.search("MEASURE 2.5", k=1), 1)
        self.assertEqual(self.retriever.search("nonexistent vocabulary term", k=5), [])

    def test_empty_corpus_and_invalid_arguments(self) -> None:
        self.assertEqual(bm25.BM25Retriever([]).search("anything", k=3), [])
        with self.assertRaises(ValueError):
            self.retriever.search("   ", k=3)
        with self.assertRaises(ValueError):
            self.retriever.search("anything", k=0)


if __name__ == "__main__":
    absl.testing.absltest.main()
