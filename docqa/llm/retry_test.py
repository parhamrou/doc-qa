import absl.testing.absltest

from docqa.llm import base, retry


class _RateLimitError(Exception):
    status_code = 429


class _FlakyModel:
    provider = "fake"
    model = "flaky"

    def __init__(self, errors: list[Exception]) -> None:
        self.errors = errors
        self.calls = 0

    def complete(
        self,
        messages: list[base.ChatMessage],
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> base.Completion:
        del messages, max_output_tokens, temperature
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return base.Completion(
            text="ok",
            input_tokens=1,
            output_tokens=1,
            model=self.model,
            latency_seconds=0.1,
        )


class RetryingChatModelTest(absl.testing.absltest.TestCase):
    def test_retries_transient_errors_with_exponential_backoff(self) -> None:
        inner = _FlakyModel([_RateLimitError("429"), _RateLimitError("429")])
        sleeps: list[float] = []
        model = retry.RetryingChatModel(inner, max_attempts=3, base_delay_seconds=2.0, sleep=sleeps.append)

        completion = model.complete([base.ChatMessage(role="user", content="hi")])

        self.assertEqual(completion.text, "ok")
        self.assertEqual(inner.calls, 3)
        self.assertEqual(sleeps, [2.0, 4.0])
        self.assertEqual((model.provider, model.model), ("fake", "flaky"))

    def test_does_not_retry_non_transient_errors(self) -> None:
        class _BadRequest(Exception):
            status_code = 400

        inner = _FlakyModel([_BadRequest("bad")])
        sleeps: list[float] = []
        model = retry.RetryingChatModel(inner, max_attempts=3, sleep=sleeps.append)

        with self.assertRaises(_BadRequest):
            model.complete([base.ChatMessage(role="user", content="hi")])

        self.assertEqual(inner.calls, 1)
        self.assertEqual(sleeps, [])

    def test_gives_up_after_max_attempts(self) -> None:
        inner = _FlakyModel([_RateLimitError("429"), _RateLimitError("429")])
        sleeps: list[float] = []
        model = retry.RetryingChatModel(inner, max_attempts=2, base_delay_seconds=1.0, sleep=sleeps.append)

        with self.assertRaises(_RateLimitError):
            model.complete([base.ChatMessage(role="user", content="hi")])

        self.assertEqual(inner.calls, 2)
        self.assertEqual(sleeps, [1.0])

    def test_rejects_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            retry.RetryingChatModel(_FlakyModel([]), max_attempts=0)
        with self.assertRaises(ValueError):
            retry.RetryingChatModel(_FlakyModel([]), base_delay_seconds=-1)


if __name__ == "__main__":
    absl.testing.absltest.main()
