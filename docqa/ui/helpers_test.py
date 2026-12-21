import pathlib

import absl.testing.absltest
import pymupdf

from docqa.answering import answer
from docqa.index import store
from docqa.retrieval.base import RetrievalHit
from docqa.ui import helpers


class _Upload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class _FakeEmbedder:
    model_name = "fake"
    max_tokens = 50
    dimension = 2

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def _pdf_bytes() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Risks should be measured before launch.")
    data = document.tobytes()
    document.close()
    return data


class HelpersTest(absl.testing.absltest.TestCase):
    def test_result_to_state_marks_used_chunks(self) -> None:
        result = answer.AnswerResult(
            answer="Risks are measured [a.pdf, p. 3].",
            citations=[answer.Citation(source="a.pdf", page=3)],
            invalid_citations=[answer.Citation(source="bad.pdf", page=9)],
            retrieved=[
                RetrievalHit(source="a.pdf", page=3, index=0, text="used text", score=0.9),
                RetrievalHit(source="b.pdf", page=7, index=1, text="unused text", score=0.8),
            ],
            used=[RetrievalHit(source="a.pdf", page=3, index=0, text="used text", score=0.9)],
            model="test-model",
            input_tokens=100,
            output_tokens=20,
            llm_latency_seconds=0.5,
            total_latency_seconds=0.6,
            cost_usd=0.0,
            refused=False,
            refusal_reason=None,
        )

        state = helpers.result_to_state("How are risks handled?", result)

        self.assertEqual(state["citations"], [{"source": "a.pdf", "page": 3}])
        self.assertEqual(state["invalid_citations"], [{"source": "bad.pdf", "page": 9}])
        self.assertEqual([chunk["used"] for chunk in state["retrieved"]], [True, False])
        self.assertEqual([chunk["score"] for chunk in state["retrieved"]], [0.9, 0.8])
        self.assertEqual(state["stats"]["model"], "test-model")
        self.assertEqual(helpers.format_citations(state["citations"]), "a.pdf, p. 3")
        self.assertIn("Cost:** $0.000000", helpers.format_stats(state["stats"]))

    def test_load_secrets_into_env_sets_missing_without_overwriting(self) -> None:
        env = {"GEMINI_API_KEY": "existing"}

        helpers.load_secrets_into_env(
            {
                "GEMINI_API_KEY": "secret",
                "LLM_MODEL": "model-x",
                "RETRIEVAL_MODE": "hybrid",
                "REFUSAL_SCORE_THRESHOLD": "0.02",
                "IGNORED": "value",
            },
            env=env,
        )

        self.assertEqual(
            env,
            {
                "GEMINI_API_KEY": "existing",
                "LLM_MODEL": "model-x",
                "RETRIEVAL_MODE": "hybrid",
                "REFUSAL_SCORE_THRESHOLD": "0.02",
            },
        )

    def test_save_uploaded_pdfs_saves_and_rejects_non_pdf(self) -> None:
        directory = pathlib.Path(self.create_tempdir().full_path) / "pdfs"

        saved = helpers.save_uploaded_pdfs([_Upload("report.pdf", b"%PDF-test")], directory)

        self.assertEqual(saved[0].read_bytes(), b"%PDF-test")
        self.assertEqual(saved[0].name, "report.pdf")
        with self.assertRaises(ValueError):
            helpers.save_uploaded_pdfs([_Upload("notes.txt", b"hi")], directory)
        with self.assertRaises(ValueError):
            helpers.save_uploaded_pdfs([], directory)

    def test_build_upload_index_creates_searchable_index(self) -> None:
        work_dir = pathlib.Path(self.create_tempdir().full_path)

        index_dir = helpers.build_upload_index(
            [_Upload("upload.pdf", _pdf_bytes())],
            work_dir,
            _FakeEmbedder(),
            chunk_size_tokens=10,
            overlap_tokens=2,
        )

        self.assertTrue((index_dir / "config.json").exists())
        self.assertEqual(store.ChunkStore(index_dir).count(), 1)


if __name__ == "__main__":
    absl.testing.absltest.main()
