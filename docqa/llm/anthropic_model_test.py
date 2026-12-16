import types

import absl.testing.absltest

from docqa.llm import anthropic_model, base


class _FakeAnthropicClient:
    def __init__(self, response: types.SimpleNamespace) -> None:
        self.requests: list[dict] = []
        self.messages = types.SimpleNamespace(create=self._create)
        self._response = response

    def _create(self, **kwargs: object) -> types.SimpleNamespace:
        self.requests.append(dict(kwargs))
        return self._response


class AnthropicChatModelTest(absl.testing.absltest.TestCase):
    def test_complete_splits_system_and_joins_text_blocks(self) -> None:
        response = types.SimpleNamespace(
            content=[
                types.SimpleNamespace(type="text", text="First. "),
                types.SimpleNamespace(type="tool_use", text="ignored"),
                types.SimpleNamespace(type="text", text="Second."),
            ],
            usage=types.SimpleNamespace(input_tokens=20, output_tokens=5),
        )
        fake = _FakeAnthropicClient(response)
        model = anthropic_model.AnthropicChatModel(model="claude-test", api_key="test", client=fake)

        completion = model.complete(
            [
                base.ChatMessage(role="system", content="rule one"),
                base.ChatMessage(role="system", content="rule two"),
                base.ChatMessage(role="user", content="question"),
            ],
            max_output_tokens=200,
        )

        self.assertEqual(completion.text, "First. Second.")
        self.assertEqual(completion.input_tokens, 20)
        self.assertEqual(completion.output_tokens, 5)
        self.assertEqual(completion.model, "claude-test")
        self.assertGreaterEqual(completion.latency_seconds, 0.0)
        self.assertEqual((model.provider, model.model), ("anthropic", "claude-test"))
        self.assertEqual(
            fake.requests[0],
            {
                "model": "claude-test",
                "max_tokens": 200,
                "system": "rule one\n\nrule two",
                "messages": [{"role": "user", "content": "question"}],
            },
        )

    def test_uses_default_max_tokens(self) -> None:
        response = types.SimpleNamespace(content=[], usage=None)
        fake = _FakeAnthropicClient(response)
        model = anthropic_model.AnthropicChatModel(model="claude-test", api_key="test", client=fake)

        completion = model.complete([base.ChatMessage(role="user", content="hi")])

        self.assertEqual(completion.text, "")
        self.assertEqual(fake.requests[0]["max_tokens"], 1024)


if __name__ == "__main__":
    absl.testing.absltest.main()
