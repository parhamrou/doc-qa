import json
import pathlib

import absl.testing.absltest

from docqa.evaluation import questions

_REAL_QUESTIONS = pathlib.Path(__file__).resolve().parents[2] / "eval" / "questions.json"


class LoadQuestionsTest(absl.testing.absltest.TestCase):
    def test_real_eval_set_has_20_answerable_and_10_unanswerable(self) -> None:
        loaded = questions.load_questions(_REAL_QUESTIONS)

        answerable = [question for question in loaded if question.answerable]
        unanswerable = [question for question in loaded if not question.answerable]
        self.assertLen(answerable, 20)
        self.assertLen(unanswerable, 10)
        self.assertTrue(all(question.answer and question.source and question.page for question in answerable))
        self.assertTrue(
            all(
                question.answer is None and question.source is None and question.page is None
                for question in unanswerable
            )
        )

    def test_duplicate_ids_raise(self) -> None:
        path = pathlib.Path(self.create_tempdir().full_path) / "questions.json"
        raw = [
            {
                "id": "q1",
                "question": "One?",
                "answer": "answer",
                "answerable": True,
                "source": "a.pdf",
                "page": 1,
            },
            {
                "id": "q1",
                "question": "Two?",
                "answer": None,
                "answerable": False,
                "source": None,
                "page": None,
            },
        ]
        path.write_text(json.dumps(raw))

        with self.assertRaises(ValueError):
            questions.load_questions(path)

    def test_unanswerable_with_source_raises(self) -> None:
        path = pathlib.Path(self.create_tempdir().full_path) / "questions.json"
        raw = [
            {
                "id": "u1",
                "question": "Out of scope?",
                "answer": None,
                "answerable": False,
                "source": "a.pdf",
                "page": None,
            }
        ]
        path.write_text(json.dumps(raw))

        with self.assertRaises(ValueError):
            questions.load_questions(path)


if __name__ == "__main__":
    absl.testing.absltest.main()
