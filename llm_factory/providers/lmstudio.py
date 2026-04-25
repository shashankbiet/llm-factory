from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ..config import LM_STUDIO_API_KEY, LM_STUDIO_BASE_URL
from ..interfaces import ChatModelProvider, EmbeddingProvider


class LMStudioChatModelProvider(ChatModelProvider):
    def __init__(self, model: str, temperature: float, **kwargs: Any) -> None:
        self.model = model
        self.temperature = temperature
        self.kwargs = kwargs

    def create(self) -> ChatOpenAI:
        return ChatOpenAI(
            model=self.model,
            temperature=self.temperature,
            base_url=LM_STUDIO_BASE_URL,
            api_key=LM_STUDIO_API_KEY,
            **self.kwargs,
        )


class LMStudioEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str, dimensions: int | None = None, **kwargs: Any) -> None:
        self.model = model
        self.dimensions = dimensions
        self.kwargs = kwargs

    def create(self) -> OpenAIEmbeddings:
        options = {
            "model": self.model,
            "base_url": LM_STUDIO_BASE_URL,
            "api_key": LM_STUDIO_API_KEY,
            "check_embedding_ctx_length": False,
            "tiktoken_enabled": False,
            **self.kwargs,
        }
        if self.dimensions is not None:
            options["dimensions"] = self.dimensions
        return OpenAIEmbeddings(**options)
