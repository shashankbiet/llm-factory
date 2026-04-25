from typing import Any

from langchain_openai import ChatOpenAI, OpenAI, OpenAIEmbeddings

from ..interfaces import ChatModelProvider, CompletionModelProvider, EmbeddingProvider


class OpenAIChatModelProvider(ChatModelProvider):
    def __init__(self, model: str, temperature: float, **kwargs: Any) -> None:
        self.model = model
        self.temperature = temperature
        self.kwargs = kwargs

    def create(self) -> ChatOpenAI:
        return ChatOpenAI(model=self.model, temperature=self.temperature, **self.kwargs)


class OpenAICompletionModelProvider(CompletionModelProvider):
    def __init__(self, model: str, temperature: float, **kwargs: Any) -> None:
        self.model = model
        self.temperature = temperature
        self.kwargs = kwargs

    def create(self) -> OpenAI:
        return OpenAI(model=self.model, temperature=self.temperature, **self.kwargs)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, model: str, dimensions: int | None = None, **kwargs: Any) -> None:
        self.model = model
        self.dimensions = dimensions
        self.kwargs = kwargs

    def create(self) -> OpenAIEmbeddings:
        options = {"model": self.model, **self.kwargs}
        if self.dimensions is not None:
            options["dimensions"] = self.dimensions
        return OpenAIEmbeddings(**options)
