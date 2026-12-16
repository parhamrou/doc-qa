"""Builds the configured chat model from environment variables."""

import os

from docqa.llm import anthropic_model, base, openai_compat

DEFAULT_PROVIDER = "gemini"
OPENAI_COMPATIBLE_BASE_URLS: dict[str, str | None] = {
    "openai": None,
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}
DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "meta-llama/llama-3.3-70b-instruct:free",
    "gemini": "gemini-3.1-flash-lite",
    "anthropic": "claude-sonnet-4-5",
}
PROVIDER_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def _api_key(provider: str) -> str:
    env_name = PROVIDER_KEY_ENV[provider]
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get(env_name)
    if not api_key:
        raise ValueError(f"Missing API key for provider {provider!r}: set {env_name} or LLM_API_KEY")
    return api_key


def create_chat_model() -> base.ChatModel:
    """Creates the adapter selected by `LLM_PROVIDER` (default gemini) and `LLM_MODEL`."""
    provider = (os.environ.get("LLM_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
    if provider not in PROVIDER_KEY_ENV:
        supported = ", ".join(sorted(PROVIDER_KEY_ENV))
        raise ValueError(f"Unknown LLM_PROVIDER {provider!r}; supported: {supported}")
    model = (os.environ.get("LLM_MODEL") or "").strip() or DEFAULT_MODELS[provider]
    api_key = _api_key(provider)
    if provider == "anthropic":
        return anthropic_model.AnthropicChatModel(model=model, api_key=api_key)
    base_url = (os.environ.get("LLM_BASE_URL") or "").strip() or OPENAI_COMPATIBLE_BASE_URLS[provider]
    return openai_compat.OpenAICompatibleChatModel(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )
