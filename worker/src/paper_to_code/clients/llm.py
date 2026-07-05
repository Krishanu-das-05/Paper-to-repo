from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from paper_to_code.config import settings


@lru_cache(maxsize=4)
def get_llm(model: str | None = None, temperature: float = 0.0) -> BaseChatModel:
    provider = settings.llm_provider

    if provider == "azure_openai":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=model or settings.azure_openai_deployment,
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            temperature=temperature,
        )
    else:
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model or "claude-sonnet-4-6",
            temperature=temperature,
            api_key=settings.anthropic_api_key,
        )


def get_langfuse_handler():
    """Return a Langfuse callback handler for LangChain, or None if unavailable."""
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except (ImportError, ModuleNotFoundError):
        return None
