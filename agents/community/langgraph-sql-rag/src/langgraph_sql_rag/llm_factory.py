"""LLM Factory for creating chat models from different providers."""
import os
from typing import Any, Optional
from langchain_core.language_models import BaseChatModel


def create_chat_model(
    provider: Optional[str] = None,
    model_id: Optional[str] = None,
    temperature: float = 0.01,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_tokens: Optional[int] = None,
    **kwargs
) -> BaseChatModel:
    """
    Factory function for creating chat models from different providers.

    Args:
        provider: LLM provider (openai, anthropic, ollama, huggingface)
        model_id: Model identifier
        temperature: Sampling temperature
        api_key: API key for the provider
        base_url: Optional base URL for custom endpoints
        max_tokens: Maximum tokens in response
        **kwargs: Additional provider-specific parameters

    Returns:
        BaseChatModel instance

    Raises:
        ValueError: If provider is not supported
        ImportError: If provider package is not installed
    """
    # Use environment variables as defaults
    provider = provider or os.getenv("LLM_PROVIDER", "openai")
    model_id = model_id or os.getenv("LLM_MODEL_ID", "gpt-4")
    api_key = api_key or os.getenv("LLM_API_KEY")
    base_url = base_url or os.getenv("LLM_BASE_URL")
    temperature = float(os.getenv("LLM_TEMPERATURE", str(temperature)))

    provider = provider.lower()

    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError(
                "langchain-openai is required for OpenAI provider. "
                "Install with: pip install langchain-openai"
            )

        return ChatOpenAI(
            model=model_id,
            temperature=temperature,
            openai_api_key=api_key,
            openai_api_base=base_url,
            max_tokens=max_tokens,
            **kwargs
        )

    elif provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            raise ImportError(
                "langchain-anthropic is required for Anthropic provider. "
                "Install with: pip install langchain-anthropic"
            )

        return ChatAnthropic(
            model=model_id,
            temperature=temperature,
            anthropic_api_key=api_key,
            max_tokens=max_tokens,
            **kwargs
        )

    elif provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ImportError(
                "langchain-ollama is required for Ollama provider. "
                "Install with: pip install langchain-ollama"
            )

        return ChatOllama(
            model=model_id,
            temperature=temperature,
            base_url=base_url or "http://localhost:11434",
            **kwargs
        )

    elif provider == "huggingface":
        try:
            from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
        except ImportError:
            raise ImportError(
                "langchain-huggingface is required for HuggingFace provider. "
                "Install with: pip install langchain-huggingface"
            )

        llm = HuggingFaceEndpoint(
            repo_id=model_id,
            huggingfacehub_api_token=api_key,
            temperature=temperature,
            max_new_tokens=max_tokens,
            **kwargs
        )
        return ChatHuggingFace(llm=llm)

    else:
        raise ValueError(
            f"Unknown provider: {provider}. "
            f"Supported providers: openai, anthropic, ollama, huggingface"
        )


def create_chat_model_from_config(config: dict[str, Any]) -> BaseChatModel:
    """
    Create chat model from a configuration dictionary.

    Args:
        config: Configuration dict with keys: provider, model_id, temperature, etc.

    Returns:
        BaseChatModel instance
    """
    return create_chat_model(**config)
