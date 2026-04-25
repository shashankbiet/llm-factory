from typing import Any

from langchain_ollama import ChatOllama

from ..interfaces import ChatModelProvider


class OllamaChatModelProvider(ChatModelProvider):
    def __init__(self, model: str, temperature: float, **kwargs: Any) -> None:
        self.model = model
        self.temperature = temperature
        self.kwargs = kwargs

    def create(self) -> ChatOllama:
        return ChatOllama(model=self.model, temperature=self.temperature)
