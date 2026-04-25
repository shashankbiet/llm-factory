# llm-factory

Reusable factory package for creating LangChain-compatible chat models, completion models, and embedding models across GenAI projects.

## Why this package

- Keeps provider-specific wiring in one place.
- Exposes a typed factory API for application code.
- Lets projects switch between OpenAI-hosted and LM Studio compatible backends with minimal code changes.

## Installation

```bash
pip install -e .
```

## Supported providers

- `openai`
- `lmstudio`
- `ollama`

## Environment variables

```bash
export OPENAI_API_KEY="..."
export LLM_TEMPERATURE="0.7"
export EMBEDDING_DIMENSIONS="1536"
export LM_STUDIO_BASE_URL="http://localhost:1234/v1"
export LM_STUDIO_API_KEY="lm-studio"
```


## Usage

```python
from llm_factory import LLMFactory, Provider

chat_model = LLMFactory.create_chat_model(
    provider=Provider.OPENAI,
    model="gpt-4o-mini",
    temperature=0.2,
)

embedding_model = LLMFactory.create_embedding_model(
    provider="lmstudio",
    model="text-embedding-nomic-embed-text-v1.5",
)
```

## API

- `LLMFactory.create_chat_model(...)`
- `LLMFactory.create_completion_model(...)`
- `LLMFactory.create_embedding_model(...)`
- `LLMFactory.supported_chat_providers()`
- `LLMFactory.supported_completion_providers()`
- `LLMFactory.supported_embedding_providers()`
