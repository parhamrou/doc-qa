import pathlib

import absl.testing.absltest

from docqa.index import store
from docqa.ingest.chunk import Chunk


class ChunkStoreTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        self.path = pathlib.Path(self.create_tempdir().full_path) / "chroma"
        self.store = store.ChunkStore(self.path)
        self.chunks = [
            Chunk(source="a.pdf", page=1, index=0, text="alpha"),
            Chunk(source="a.pdf", page=2, index=0, text="beta"),
            Chunk(source="b.pdf", page=5, index=1, text="gamma"),
        ]

    def test_add_and_search_return_metadata_and_cosine_distance(self) -> None:
        self.store.add(self.chunks, [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])

        results = self.store.search([1.0, 0.0], k=2)

        self.assertLen(results, 2)
        self.assertEqual(
            (results[0].source, results[0].page, results[0].index, results[0].text),
            ("a.pdf", 1, 0, "alpha"),
        )
        self.assertAlmostEqual(results[0].distance, 0.0, places=5)
        self.assertEqual(results[1].text, "gamma")
        self.assertLess(results[0].distance, results[1].distance)

    def test_search_filters_by_source(self) -> None:
        self.store.add(self.chunks, [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])

        results = self.store.search([1.0, 0.0], k=3, source="b.pdf")

        self.assertEqual([result.text for result in results], ["gamma"])

    def test_empty_store_returns_no_results(self) -> None:
        self.assertEqual(self.store.search([1.0, 0.0], k=3), [])

    def test_add_rejects_mismatched_embedding_count(self) -> None:
        with self.assertRaises(ValueError):
            self.store.add(self.chunks, [[1.0, 0.0]])

    def test_upserting_same_chunks_does_not_grow_the_store(self) -> None:
        embeddings = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
        self.store.add(self.chunks, embeddings)
        self.store.add(self.chunks, embeddings)

        self.assertEqual(self.store.count(), 3)

    def test_reset_removes_all_chunks(self) -> None:
        self.store.add(self.chunks, [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])

        self.store.reset()

        self.assertEqual(self.store.count(), 0)
        self.assertEqual(self.store.search([1.0, 0.0], k=1), [])

    def test_index_persists_across_store_instances(self) -> None:
        self.store.add(self.chunks, [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])

        reopened = store.ChunkStore(self.path)

        self.assertEqual(reopened.count(), 3)
        self.assertEqual(reopened.search([0.0, 1.0], k=1)[0].text, "beta")

    def test_search_rejects_non_positive_k(self) -> None:
        with self.assertRaises(ValueError):
            self.store.search([1.0, 0.0], k=0)


if __name__ == "__main__":
    absl.testing.absltest.main()
