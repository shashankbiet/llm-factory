from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.llms import BaseLLM

ProviderT = TypeVar("ProviderT")


class BaseProvider(ABC, Generic[ProviderT]):
    @abstractmethod
    def create(self) -> ProviderT:
        raise NotImplementedError


class ChatModelProvider(BaseProvider[BaseChatModel], ABC):
    pass


class CompletionModelProvider(BaseProvider[BaseLLM], ABC):
    pass


class EmbeddingProvider(BaseProvider[Embeddings], ABC):
    pass
