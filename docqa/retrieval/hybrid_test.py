import absl.testing.absltest

from docqa.ingest.chunk import Chunk
from docqa.retrieval import bm25, rerank
from docqa.retrieval import hybrid as hybrid_module
from docqa.retrieval.base import RetrievalHit


class _FakeDense:
    def __init__(self, results: list[RetrievalHit]) -> None:
        self._results = results
        self.sources: list[str | None] = []

    def retrieve(self, question: str, k: int = 4, source: str | None = None) -> list[RetrievalHit]:
        del question
        self.sources.append(source)
        results = [hit for hit in self._results if source is None or hit.source == source]
        return results[:k]


class HybridRetrieverTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        self.lexical = bm25.BM25Retriever(
            [
                Chunk(source="a.pdf", page=1, index=0, text="alpha document text"),
                Chunk(source="b.pdf", page=2, index=0, text="beta document text"),
                Chunk(source="c.pdf", page=3, index=0, text="MEASURE 2.5 exact definition"),
            ]
        )
        self.dense = _FakeDense(
            [
                RetrievalHit(source="a.pdf", page=1, index=0, text="alpha document text", score=0.9),
                RetrievalHit(source="c.pdf", page=3, index=0, text="MEASURE 2.5 exact definition", score=0.8),
            ]
        )

    def test_fuses_dense_and_lexical_without_reranker(self) -> None:
        retriever = hybrid_module.HybridRetriever(self.dense, self.lexical, candidate_k=3)

        hits = retriever.retrieve("MEASURE 2.5", k=2)

        self.assertEqual([(hit.source, hit.page) for hit in hits], [("c.pdf", 3), ("a.pdf", 1)])
        self.assertAlmostEqual(hits[0].score, 1 / 62 + 1 / 61)
        self.assertEqual([hit.gate_score for hit in hits], [0.9, 0.9])
        self.assertEqual(hits[0].confidence, 0.9)

    def test_reranker_reorders_fused_candidates(self) -> None:
        calls: list[int] = []

        def scorer(question: str, texts: list[str]) -> list[float]:
            del question
            calls.append(len(texts))
            return [0.1 if "MEASURE" in text else 0.9 for text in texts]

        reranker = rerank.CrossEncoderReranker(scorer=scorer)
        retriever = hybrid_module.HybridRetriever(
            self.dense,
            self.lexical,
            reranker=reranker,
            candidate_k=3,
            rerank_candidates=3,
        )

        hits = retriever.retrieve("MEASURE 2.5", k=2)

        self.assertEqual([(hit.source, hit.page) for hit in hits], [("a.pdf", 1), ("c.pdf", 3)])
        self.assertEqual(hits[0].score, 0.9)
        self.assertIsNone(hits[0].gate_score)
        self.assertEqual(hits[0].confidence, 0.9)
        self.assertEqual(calls, [2])

    def test_validates_arguments(self) -> None:
        with self.assertRaises(ValueError):
            hybrid_module.HybridRetriever(self.dense, self.lexical, candidate_k=0)
        with self.assertRaises(ValueError):
            hybrid_module.HybridRetriever(self.dense, self.lexical, rerank_candidates=0)
        with self.assertRaises(ValueError):
            hybrid_module.HybridRetriever(self.dense, self.lexical, rrf_k=0)
        retriever = hybrid_module.HybridRetriever(self.dense, self.lexical)
        with self.assertRaises(ValueError):
            retriever.retrieve("q", k=0)
        with self.assertRaises(ValueError):
            retriever.retrieve("   ")

    def test_source_filter_applies_to_dense_and_lexical_retrieval(self) -> None:
        retriever = hybrid_module.HybridRetriever(self.dense, self.lexical, candidate_k=3)

        hits = retriever.retrieve("MEASURE 2.5", k=2, source="a.pdf")

        self.assertEqual({hit.source for hit in hits}, {"a.pdf"})
        self.assertEqual(self.dense.sources, ["a.pdf"])


if __name__ == "__main__":
    absl.testing.absltest.main()
