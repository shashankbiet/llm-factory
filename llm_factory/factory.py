from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.llms import BaseLLM

from .config import DEFAULT_EMBEDDING_DIMENSIONS, DEFAULT_TEMPERATURE
from .exceptions import UnsupportedProviderError
from .registry import (
    CHAT_MODEL_PROVIDERS,
    COMPLETION_MODEL_PROVIDERS,
    EMBEDDING_PROVIDERS,
)
from .types import Provider


class LLMFactory:
    @staticmethod
    def _normalize_provider(provider: Provider | str, capability: str) -> Provider:
        try:
            return Provider.normalize(provider)
        except (TypeError, ValueError) as exc:
            raise UnsupportedProviderError(str(provider), capability) from exc

    @staticmethod
    def create_completion_model(
        provider: Provider | str,
        model: str,
        temperature: float = DEFAULT_TEMPERATURE,
        **kwargs: Any,
    ) -> BaseLLM:
        normalized_provider = LLMFactory._normalize_provider(provider, "completion model")
        provider_cls = COMPLETION_MODEL_PROVIDERS.get(normalized_provider)
        if provider_cls is None:
            raise UnsupportedProviderError(str(provider), "completion model")
        return provider_cls(model=model, temperature=temperature, **kwargs).create()

    @staticmethod
    def create_chat_model(
        provider: Provider | str,
        model: str,
        temperature: float = DEFAULT_TEMPERATURE,
        **kwargs: Any,
    ) -> BaseChatModel:
        normalized_provider = LLMFactory._normalize_provider(provider, "chat model")
        provider_cls = CHAT_MODEL_PROVIDERS.get(normalized_provider)
        if provider_cls is None:
            raise UnsupportedProviderError(str(provider), "chat model")
        return provider_cls(model=model, temperature=temperature, **kwargs).create()

    @staticmethod
    def create_embedding_model(
        provider: Provider | str,
        model: str,
        dimensions: int | None = DEFAULT_EMBEDDING_DIMENSIONS,
        **kwargs: Any,
    ) -> Embeddings:
        normalized_provider = LLMFactory._normalize_provider(provider, "embedding model")
        provider_cls = EMBEDDING_PROVIDERS.get(normalized_provider)
        if provider_cls is None:
            raise UnsupportedProviderError(str(provider), "embedding model")
        return provider_cls(model=model, dimensions=dimensions, **kwargs).create()

    @staticmethod
    def supported_chat_providers() -> tuple[str, ...]:
        return tuple(provider.value for provider in CHAT_MODEL_PROVIDERS)

    @staticmethod
    def supported_completion_providers() -> tuple[str, ...]:
        return tuple(provider.value for provider in COMPLETION_MODEL_PROVIDERS)

    @staticmethod
    def supported_embedding_providers() -> tuple[str, ...]:
        return tuple(provider.value for provider in EMBEDDING_PROVIDERS)
