import pathlib

import absl.testing.absltest

from docqa.answering import retrieve
from docqa.index import store
from docqa.ingest.chunk import Chunk


class _FakeEmbedder:
    model_name = "fake"
    max_tokens = 20
    dimension = 2

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class RetrieverTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        path = pathlib.Path(self.create_tempdir().full_path) / "chroma"
        self.store = store.ChunkStore(path)
        self.store.add(
            [
                Chunk(source="a.pdf", page=1, index=0, text="alpha"),
                Chunk(source="a.pdf", page=2, index=0, text="beta"),
                Chunk(source="b.pdf", page=3, index=1, text="gamma"),
            ],
            [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]],
        )
        self.retriever = retrieve.Retriever(_FakeEmbedder(), self.store)

    def test_returns_top_k_with_citation_metadata(self) -> None:
        results = self.retriever.retrieve("what is alpha?", k=2)

        self.assertLen(results, 2)
        self.assertEqual(
            (results[0].source, results[0].page, results[0].index, results[0].text),
            ("a.pdf", 1, 0, "alpha"),
        )
        self.assertLess(results[0].distance, results[1].distance)

    def test_respects_k_and_source_filter(self) -> None:
        filtered = self.retriever.retrieve("anything", k=3, source="b.pdf")

        self.assertEqual([result.text for result in filtered], ["gamma"])
        self.assertLen(self.retriever.retrieve("anything", k=1), 1)

    def test_blank_question_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.retriever.retrieve("   ")


if __name__ == "__main__":
    absl.testing.absltest.main()
