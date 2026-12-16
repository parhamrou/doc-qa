import os
from unittest import mock

import absl.testing.absltest

from docqa.llm import anthropic_model, factory, openai_compat


class CreateChatModelTest(absl.testing.absltest.TestCase):
    def test_defaults_to_gemini_with_openai_compatible_endpoint(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            model = factory.create_chat_model()

        self.assertIsInstance(model, openai_compat.OpenAICompatibleChatModel)
        self.assertEqual(model.provider, "gemini")
        self.assertEqual(model.model, factory.DEFAULT_MODELS["gemini"])
        self.assertEqual(model.base_url, "https://generativelanguage.googleapis.com/v1beta/openai/")

    def test_respects_provider_model_and_base_url_overrides(self) -> None:
        env = {
            "LLM_PROVIDER": "groq",
            "LLM_MODEL": "my-model",
            "LLM_BASE_URL": "http://localhost:11434/v1",
            "GROQ_API_KEY": "groq-key",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            model = factory.create_chat_model()

        self.assertIsInstance(model, openai_compat.OpenAICompatibleChatModel)
        self.assertEqual(
            (model.provider, model.model, model.base_url), ("groq", "my-model", "http://localhost:11434/v1")
        )

    def test_creates_anthropic_adapter(self) -> None:
        env = {"LLM_PROVIDER": "anthropic", "LLM_MODEL": "claude-test", "ANTHROPIC_API_KEY": "anthropic-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            model = factory.create_chat_model()

        self.assertIsInstance(model, anthropic_model.AnthropicChatModel)
        self.assertEqual((model.provider, model.model), ("anthropic", "claude-test"))

    def test_generic_llm_api_key_works_without_provider_key(self) -> None:
        env = {"LLM_PROVIDER": "gemini", "LLM_API_KEY": "generic-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            model = factory.create_chat_model()

        self.assertEqual(model.provider, "gemini")

    def test_missing_key_raises_helpful_error(self) -> None:
        with (
            mock.patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=True),
            self.assertRaises(ValueError) as context,
        ):
            factory.create_chat_model()

        self.assertIn("GEMINI_API_KEY", str(context.exception))

    def test_unknown_provider_raises(self) -> None:
        with (
            mock.patch.dict(os.environ, {"LLM_PROVIDER": "nope", "LLM_API_KEY": "key"}, clear=True),
            self.assertRaises(ValueError),
        ):
            factory.create_chat_model()


if __name__ == "__main__":
    absl.testing.absltest.main()
