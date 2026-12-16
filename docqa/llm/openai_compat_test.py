import types

import absl.testing.absltest

from docqa.llm import base, openai_compat


class _FakeOpenAIClient:
    def __init__(self, response: types.SimpleNamespace) -> None:
        self.requests: list[dict] = []
        self._response = response
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs: object) -> types.SimpleNamespace:
        self.requests.append(dict(kwargs))
        return self._response


class OpenAICompatibleChatModelTest(absl.testing.absltest.TestCase):
    def test_complete_returns_text_usage_and_sends_request(self) -> None:
        response = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="I don't know."))],
            usage=types.SimpleNamespace(prompt_tokens=42, completion_tokens=3),
        )
        fake = _FakeOpenAIClient(response)
        model = openai_compat.OpenAICompatibleChatModel(
            provider="gemini",
            model="gemini-3.8-flash",
            api_key="test",
            base_url="https://example.test/v1",
            client=fake,
        )

        completion = model.complete(
            [base.ChatMessage(role="system", content="rules"), base.ChatMessage(role="user", content="question")],
            max_output_tokens=128,
        )

        self.assertEqual(completion.text, "I don't know.")
        self.assertEqual(completion.input_tokens, 42)
        self.assertEqual(completion.output_tokens, 3)
        self.assertEqual(completion.model, "gemini-3.8-flash")
        self.assertGreaterEqual(completion.latency_seconds, 0.0)
        self.assertEqual(
            (model.provider, model.model, model.base_url), ("gemini", "gemini-3.8-flash", "https://example.test/v1")
        )
        self.assertEqual(
            fake.requests[0],
            {
                "model": "gemini-3.8-flash",
                "messages": [
                    {"role": "system", "content": "rules"},
                    {"role": "user", "content": "question"},
                ],
                "max_tokens": 128,
            },
        )

    def test_handles_missing_content_usage_and_max_tokens(self) -> None:
        response = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=None))],
            usage=None,
        )
        fake = _FakeOpenAIClient(response)
        model = openai_compat.OpenAICompatibleChatModel(provider="openai", model="m", api_key="test", client=fake)

        completion = model.complete([base.ChatMessage(role="user", content="hi")])

        self.assertEqual(completion.text, "")
        self.assertEqual((completion.input_tokens, completion.output_tokens), (0, 0))
        self.assertNotIn("max_tokens", fake.requests[0])


if __name__ == "__main__":
    absl.testing.absltest.main()
