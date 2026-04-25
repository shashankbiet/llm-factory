from llm_factory.providers.ollama import OllamaChatModelProvider

from .interfaces import ChatModelProvider, CompletionModelProvider, EmbeddingProvider
from .providers import (
    LMStudioChatModelProvider,
    LMStudioEmbeddingProvider,
    OpenAIChatModelProvider,
    OpenAICompletionModelProvider,
    OpenAIEmbeddingProvider,
)
from .types import Provider

COMPLETION_MODEL_PROVIDERS: dict[Provider, type[CompletionModelProvider]] = {
    Provider.OPENAI: OpenAICompletionModelProvider,
}

CHAT_MODEL_PROVIDERS: dict[Provider, type[ChatModelProvider]] = {
    Provider.OPENAI: OpenAIChatModelProvider,
    Provider.LMSTUDIO: LMStudioChatModelProvider,
    Provider.OLLAMA: OllamaChatModelProvider,
}

EMBEDDING_PROVIDERS: dict[Provider, type[EmbeddingProvider]] = {
    Provider.OPENAI: OpenAIEmbeddingProvider,
    Provider.LMSTUDIO: LMStudioEmbeddingProvider,
}
