import json
import pathlib

import absl.testing.absltest

from docqa.evaluation import retrieval_questions

_REAL_QUESTIONS = pathlib.Path(__file__).resolve().parents[2] / "eval" / "retrieval_questions.json"


class LoadRetrievalQuestionsTest(absl.testing.absltest.TestCase):
    def test_real_benchmark_has_50_queries_20_natural_and_30_exact(self) -> None:
        loaded = retrieval_questions.load_retrieval_questions(_REAL_QUESTIONS)

        self.assertLen(loaded, 50)
        self.assertEqual(sum(1 for question in loaded if question.kind == "natural"), 20)
        self.assertEqual(sum(1 for question in loaded if question.kind == "exact"), 30)
        self.assertTrue(all(question.source and question.page >= 1 for question in loaded))

    def test_rejects_duplicate_ids_bad_kind_and_bad_page(self) -> None:
        base = {"id": "r1", "question": "What?", "source": "a.pdf", "page": 1, "kind": "exact"}
        path = pathlib.Path(self.create_tempdir().full_path) / "questions.json"
        path.write_text(json.dumps([base, base]))
        with self.assertRaises(ValueError):
            retrieval_questions.load_retrieval_questions(path)
        path.write_text(json.dumps([{**base, "kind": "other"}]))
        with self.assertRaises(ValueError):
            retrieval_questions.load_retrieval_questions(path)
        path.write_text(json.dumps([{**base, "page": 0}]))
        with self.assertRaises(ValueError):
            retrieval_questions.load_retrieval_questions(path)
        path.write_text(json.dumps([{**base, "extra": 1}]))
        with self.assertRaises(ValueError):
            retrieval_questions.load_retrieval_questions(path)


if __name__ == "__main__":
    absl.testing.absltest.main()
