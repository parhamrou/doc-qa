import json
import pathlib

import absl.testing.absltest
import pymupdf

from docqa.index import builder, store
from docqa.ingest.chunk import Chunk


class _FakeEmbedder:
    model_name = "fake"
    max_tokens = 20
    dimension = 2

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text.split())), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text.split())), 1.0]


def _write_pdf(path: pathlib.Path, page_texts: list[str]) -> None:
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        page.insert_text((72, 72), text)
    document.save(path)
    document.close()


class BuildIndexTest(absl.testing.absltest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = pathlib.Path(self.create_tempdir().full_path)
        self.corpus_dir = self.temp_dir / "corpus"
        self.corpus_dir.mkdir()
        _write_pdf(self.corpus_dir / "a.pdf", ["One two three four five six seven eight nine ten.", ""])
        _write_pdf(self.corpus_dir / "b.pdf", ["Alpha beta gamma."])
        self.index_dir = self.temp_dir / "chroma"

    def test_builds_index_with_metadata_and_config(self) -> None:
        chunks = builder.build_index(
            self.corpus_dir,
            self.index_dir,
            _FakeEmbedder(),
            chunk_size_tokens=10,
            overlap_tokens=2,
            batch_size_chunks=2,
        )

        self.assertGreater(len(chunks), 1)
        self.assertEqual(store.ChunkStore(self.index_dir).count(), len(chunks))
        config = json.loads((self.index_dir / "config.json").read_text())
        self.assertEqual(
            config,
            {
                "embedding_model": "fake",
                "dimension": 2,
                "chunk_size_tokens": 10,
                "overlap_tokens": 2,
                "pages": 3,
                "chunks": len(chunks),
            },
        )

    def test_rebuild_clears_stale_chunks(self) -> None:
        stale_store = store.ChunkStore(self.index_dir)
        stale_store.add([Chunk(source="old.pdf", page=1, index=0, text="stale")], [[1.0, 1.0]])

        chunks = builder.build_index(
            self.corpus_dir, self.index_dir, _FakeEmbedder(), chunk_size_tokens=10, overlap_tokens=2
        )

        rebuilt = store.ChunkStore(self.index_dir)
        self.assertEqual(rebuilt.count(), len(chunks))
        self.assertNotIn("stale", [result.text for result in rebuilt.search([1.0, 1.0], k=10)])

    def test_chunk_size_above_embedding_limit_raises(self) -> None:
        with self.assertRaises(ValueError):
            builder.build_index(self.corpus_dir, self.index_dir, _FakeEmbedder(), chunk_size_tokens=21)

    def test_missing_pdfs_raise(self) -> None:
        empty_dir = self.temp_dir / "empty"
        empty_dir.mkdir()
        with self.assertRaises(FileNotFoundError):
            builder.build_index(empty_dir, self.index_dir, _FakeEmbedder(), chunk_size_tokens=10, overlap_tokens=2)


if __name__ == "__main__":
    absl.testing.absltest.main()
