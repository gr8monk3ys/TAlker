"""
Chat models and embeddings from several providers, behind two factories.

Chat: OpenAI, Anthropic, Google, Cohere, Ollama (local).
Embeddings: OpenAI, Cohere, Ollama (local), HuggingFace (local).
"""

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, LLMResult

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_LLM = "gpt-6-luna"
DEFAULT_EMBEDDING = "text-embedding-3-large"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class LLMProvider(Enum):
    """Supported LLM providers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    COHERE = "cohere"
    OLLAMA = "ollama"


class EmbeddingProvider(Enum):
    """Supported embedding providers."""

    OPENAI = "openai"
    COHERE = "cohere"
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"


@dataclass
class ModelInfo:
    """A chat model. ``None`` means unknown, never zero."""

    name: str
    provider: LLMProvider
    context_window: int | None = None
    input_cost_per_1k: float | None = None  # USD per 1K tokens
    output_cost_per_1k: float | None = None
    is_local: bool = False
    description: str = ""


@dataclass
class EmbeddingInfo:
    """An embedding model. ``None`` means unknown, never zero."""

    name: str
    provider: EmbeddingProvider
    dimensions: int
    cost_per_1k: float | None = None  # USD per 1K tokens
    is_local: bool = False
    description: str = ""


def _hosted(
    name: str,
    provider: LLMProvider,
    context_window: int,
    per_million: tuple[float, float] | None,
    description: str,
) -> ModelInfo:
    """A paid model, priced the way the providers print it: USD per 1M tokens."""
    read, wrote = per_million or (None, None)
    return ModelInfo(
        name=name,
        provider=provider,
        context_window=context_window,
        input_cost_per_1k=None if read is None else read / 1000,
        output_cost_per_1k=None if wrote is None else wrote / 1000,
        description=description,
    )


def _local(name: str, context_window: int, description: str) -> ModelInfo:
    return ModelInfo(
        name=name,
        provider=LLMProvider.OLLAMA,
        context_window=context_window,
        input_cost_per_1k=0.0,
        output_cost_per_1k=0.0,
        is_local=True,
        description=description,
    )


# Standard prices from the providers' own pricing pages, read 2026-12-26.
# Prices and model names go out of date: any other model name works too, with
# LLM_PROVIDER set, and its cost is then shown as unknown.
LLM_MODELS: dict[str, ModelInfo] = {
    m.name: m
    for m in (
        # https://developers.openai.com/api/docs/pricing
        _hosted(
            "gpt-6-luna",
            LLMProvider.OPENAI,
            1_050_000,
            (0.10, 0.50),
            "OpenAI's small, cheap model",
        ),
        _hosted(
            "gpt-6.2-sol",
            LLMProvider.OPENAI,
            1_050_000,
            (2.00, 10.00),
            "OpenAI's mid-sized model",
        ),
        # https://platform.claude.com/docs/en/about-claude/pricing
        # Haiku costs five times this for prompts over 100K tokens, which
        # this app never sends.
        _hosted(
            "claude-haiku-5-5",
            LLMProvider.ANTHROPIC,
            1_000_000,
            (0.10, 0.50),
            "Anthropic's small, cheap model",
        ),
        _hosted(
            "claude-sonnet-5-6",
            LLMProvider.ANTHROPIC,
            1_000_000,
            (2.00, 10.00),
            "Anthropic's mid-sized model",
        ),
        # https://ai.google.dev/gemini-api/docs/pricing
        _hosted(
            "gemini-3.5-flash-lite",
            LLMProvider.GOOGLE,
            1_000_000,
            (0.30, 2.50),
            "Google's small, cheap model",
        ),
        # The price from 2027-01-01; it is half that until then.
        _hosted(
            "gemini-3.8-flash",
            LLMProvider.GOOGLE,
            1_000_000,
            (1.50, 7.50),
            "Google's mid-sized model",
        ),
        # https://cohere.com/pricing
        _hosted(
            "command-r-plus-08-2024",
            LLMProvider.COHERE,
            128_000,
            (2.50, 10.00),
            "Cohere model built for retrieval",
        ),
        # Not on Cohere's price list.
        _hosted(
            "command-a-03-2025",
            LLMProvider.COHERE,
            256_000,
            None,
            "Cohere's newer general model",
        ),
        _local("llama3.1:8b", 128_000, "Meta's Llama 3.1 8B"),
        _local("llama3.1:70b", 128_000, "Meta's Llama 3.1 70B, needs a large GPU"),
        _local("mistral:7b", 32_000, "Mistral 7B"),
        _local("mixtral:8x7b", 32_000, "Mixtral 8x7B"),
        _local("phi3:medium", 128_000, "Microsoft's Phi-3 Medium"),
        _local("qwen2.5:7b", 128_000, "Alibaba's Qwen 2.5 7B"),
        _local("deepseek-r1:8b", 64_000, "DeepSeek R1 8B, reasons before answering"),
    )
}

EMBEDDING_MODELS: dict[str, EmbeddingInfo] = {
    # OpenAI
    "text-embedding-3-large": EmbeddingInfo(
        name="text-embedding-3-large",
        provider=EmbeddingProvider.OPENAI,
        dimensions=3072,
        cost_per_1k=0.00013,
        description="OpenAI embeddings, large",
    ),
    "text-embedding-3-small": EmbeddingInfo(
        name="text-embedding-3-small",
        provider=EmbeddingProvider.OPENAI,
        dimensions=1536,
        cost_per_1k=0.00002,
        description="OpenAI embeddings, small",
    ),
    # Cohere (no price on its price list)
    "embed-english-v3.0": EmbeddingInfo(
        name="embed-english-v3.0",
        provider=EmbeddingProvider.COHERE,
        dimensions=1024,
        description="Cohere English embeddings",
    ),
    "embed-multilingual-v3.0": EmbeddingInfo(
        name="embed-multilingual-v3.0",
        provider=EmbeddingProvider.COHERE,
        dimensions=1024,
        description="Cohere multilingual embeddings",
    ),
    # Ollama (Local)
    "nomic-embed-text": EmbeddingInfo(
        name="nomic-embed-text",
        provider=EmbeddingProvider.OLLAMA,
        dimensions=768,
        cost_per_1k=0.0,
        is_local=True,
        description="Nomic AI embeddings via Ollama",
    ),
    "mxbai-embed-large": EmbeddingInfo(
        name="mxbai-embed-large",
        provider=EmbeddingProvider.OLLAMA,
        dimensions=1024,
        cost_per_1k=0.0,
        is_local=True,
        description="MixedBread AI large embeddings",
    ),
    "all-minilm": EmbeddingInfo(
        name="all-minilm",
        provider=EmbeddingProvider.OLLAMA,
        dimensions=384,
        cost_per_1k=0.0,
        is_local=True,
        description="Sentence Transformers MiniLM via Ollama",
    ),
    # HuggingFace (Local)
    "BAAI/bge-large-en-v1.5": EmbeddingInfo(
        name="BAAI/bge-large-en-v1.5",
        provider=EmbeddingProvider.HUGGINGFACE,
        dimensions=1024,
        cost_per_1k=0.0,
        is_local=True,
        description="BGE Large",
    ),
    "sentence-transformers/all-mpnet-base-v2": EmbeddingInfo(
        name="sentence-transformers/all-mpnet-base-v2",
        provider=EmbeddingProvider.HUGGINGFACE,
        dimensions=768,
        cost_per_1k=0.0,
        is_local=True,
        description="MPNet",
    ),
    "BAAI/bge-small-en-v1.5": EmbeddingInfo(
        name="BAAI/bge-small-en-v1.5",
        provider=EmbeddingProvider.HUGGINGFACE,
        dimensions=384,
        cost_per_1k=0.0,
        is_local=True,
        description="BGE Small - small enough for a laptop CPU",
    ),
}


@dataclass
class ProviderConfig:
    """Which models to use, and how."""

    llm_model: str = DEFAULT_LLM
    embedding_model: str = DEFAULT_EMBEDDING
    temperature: float = 0.1

    # Needed only for a chat model that is not in LLM_MODELS.
    llm_provider: str | None = None

    ollama_base_url: str = DEFAULT_OLLAMA_URL
    huggingface_device: str = "cpu"  # or "cuda", "mps"

    def get_llm_info(self) -> ModelInfo:
        """Get info about the configured LLM."""
        if self.llm_model in LLM_MODELS:
            return LLM_MODELS[self.llm_model]
        if not self.llm_provider:
            raise ValueError(
                f"Unknown model '{self.llm_model}'. Set LLM_PROVIDER to one of: "
                + ", ".join(p.value for p in LLMProvider)
            )
        provider = LLMProvider(self.llm_provider)
        if provider == LLMProvider.OLLAMA:
            return ModelInfo(self.llm_model, provider, None, 0.0, 0.0, is_local=True)
        return ModelInfo(self.llm_model, provider)

    def get_embedding_info(self) -> EmbeddingInfo:
        """Get info about the configured embedding model."""
        if self.embedding_model not in EMBEDDING_MODELS:
            raise ValueError(
                f"Unknown embedding model '{self.embedding_model}'. Choose one of: "
                + ", ".join(EMBEDDING_MODELS)
            )
        return EMBEDDING_MODELS[self.embedding_model]


def takes_temperature(provider: LLMProvider) -> bool:
    """Current OpenAI, Anthropic and Google models reject or ignore it."""
    return provider in (LLMProvider.COHERE, LLMProvider.OLLAMA)


class TokenTracker:
    """Token counts and costs, one entry per model call."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def track(
        self,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
        info: ModelInfo | None = None,
    ) -> dict[str, Any]:
        """Record one call. ``None`` tokens mean the provider sent no counts."""
        info = info or LLM_MODELS.get(model)
        cost = None
        if (
            info is not None
            and info.input_cost_per_1k is not None
            and info.output_cost_per_1k is not None
            and input_tokens is not None
            and output_tokens is not None
        ):
            cost = (
                input_tokens * info.input_cost_per_1k
                + output_tokens * info.output_cost_per_1k
            ) / 1000
        call = {
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
        }
        self.calls.append(call)
        return call

    def get_total_cost(self) -> float:
        """Cost of the calls whose price is known."""
        return sum(c["cost"] or 0.0 for c in self.calls)

    def get_summary(self, since: int = 0) -> dict[str, Any]:
        """Totals over the calls from number ``since`` on."""
        calls = self.calls[since:]
        by_model: dict[str, dict[str, Any]] = {}
        for call in calls:
            entry = by_model.setdefault(
                call["model"],
                {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_cost": 0.0,
                    "calls": 0,
                    "calls_without_tokens": 0,
                    "calls_without_cost": 0,
                },
            )
            entry["input_tokens"] += call["input_tokens"] or 0
            entry["output_tokens"] += call["output_tokens"] or 0
            entry["total_cost"] += call["cost"] or 0.0
            entry["calls"] += 1
            entry["calls_without_tokens"] += call["input_tokens"] is None
            entry["calls_without_cost"] += call["cost"] is None

        models = by_model.values()
        return {
            "by_model": by_model,
            "total_calls": len(calls),
            "total_tokens": sum(m["input_tokens"] + m["output_tokens"] for m in models),
            "total_cost": sum(m["total_cost"] for m in models),
            "calls_without_tokens": sum(m["calls_without_tokens"] for m in models),
            "calls_without_cost": sum(m["calls_without_cost"] for m in models),
        }

    def reset(self) -> None:
        """Reset usage tracking."""
        self.calls = []


class UsageRecorder(BaseCallbackHandler):
    """Copies the token counts in each provider response to a TokenTracker."""

    # A failure to count must be seen, not logged and forgotten.
    raise_error = True

    def __init__(self, tracker: TokenTracker, model: ModelInfo):
        self.tracker = tracker
        self.model = model

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        generation = response.generations[0][0]
        usage = (
            getattr(generation.message, "usage_metadata", None)
            if isinstance(generation, ChatGeneration)
            else None
        ) or {}
        self.tracker.track(
            self.model.name,
            usage.get("input_tokens"),
            usage.get("output_tokens"),
            info=self.model,
        )


class LLMFactory:
    """Factory for creating LLM instances from different providers."""

    @staticmethod
    def create(
        config: ProviderConfig, callbacks: list[BaseCallbackHandler] | None = None
    ) -> BaseChatModel:
        """Create an LLM instance based on configuration."""
        provider = config.get_llm_info().provider

        kwargs: dict[str, Any] = {"model": config.llm_model}
        if takes_temperature(provider):
            kwargs["temperature"] = config.temperature
        if callbacks:
            kwargs["callbacks"] = callbacks

        if provider == LLMProvider.OPENAI:
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(**kwargs)

        if provider == LLMProvider.ANTHROPIC:
            from langchain_anthropic import ChatAnthropic

            # The API requires a limit, and thinking counts towards it.
            return ChatAnthropic(max_tokens_to_sample=16_000, **kwargs)

        if provider == LLMProvider.GOOGLE:
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(**kwargs)

        if provider == LLMProvider.COHERE:
            from langchain_cohere import ChatCohere

            return ChatCohere(base_url=os.getenv("CO_API_URL"), **kwargs)

        from langchain_ollama import ChatOllama

        return ChatOllama(base_url=config.ollama_base_url, **kwargs)


class EmbeddingFactory:
    """Factory for creating embedding instances from different providers."""

    @staticmethod
    def create(config: ProviderConfig) -> Embeddings:
        """Create an embedding instance based on configuration."""
        info = config.get_embedding_info()

        if info.provider == EmbeddingProvider.OPENAI:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(
                model=info.name,
                dimensions=info.dimensions,
                # Chunks are far below the 8191-token limit; the check would
                # download a tokenizer first.
                check_embedding_ctx_length=False,
            )

        if info.provider == EmbeddingProvider.COHERE:
            from langchain_cohere import CohereEmbeddings

            # Its own validator fills in the clients the type checker asks for.
            return CohereEmbeddings(  # type: ignore[call-arg]
                model=info.name, base_url=os.getenv("CO_API_URL")
            )

        if info.provider == EmbeddingProvider.OLLAMA:
            from langchain_ollama import OllamaEmbeddings

            return OllamaEmbeddings(model=info.name, base_url=config.ollama_base_url)

        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=info.name,
            model_kwargs={"device": config.huggingface_device},
            encode_kwargs={"normalize_embeddings": True},
        )


def ollama_url() -> str:
    return os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL


def check_ollama_availability(base_url: str | None = None) -> bool:
    """Check if Ollama is running and available."""
    try:
        response = requests.get(f"{base_url or ollama_url()}/api/tags", timeout=2)
        return response.status_code == 200
    except Exception:
        return False


def get_available_ollama_models(base_url: str | None = None) -> list[str]:
    """Get list of models available in local Ollama instance."""
    try:
        response = requests.get(f"{base_url or ollama_url()}/api/tags", timeout=5)
        if response.status_code == 200:
            return [model["name"] for model in response.json().get("models", [])]
    except Exception as e:
        logger.warning(f"Failed to get Ollama models: {e}")
    return []


def get_models_by_provider(provider: LLMProvider) -> list[ModelInfo]:
    """Get all models for a specific provider."""
    return [m for m in LLM_MODELS.values() if m.provider == provider]


def get_embeddings_by_provider(provider: EmbeddingProvider) -> list[EmbeddingInfo]:
    """Get all embedding models for a specific provider."""
    return [e for e in EMBEDDING_MODELS.values() if e.provider == provider]


def get_local_models() -> list[ModelInfo]:
    """Get all local (offline) models."""
    return [m for m in LLM_MODELS.values() if m.is_local]


def get_local_embeddings() -> list[EmbeddingInfo]:
    """Get all local (offline) embedding models."""
    return [e for e in EMBEDDING_MODELS.values() if e.is_local]


def validate_api_keys() -> dict[str, bool]:
    """Check which API keys are configured."""
    return {
        "openai": bool(os.getenv("OPENAI_API_KEY")),
        "anthropic": bool(os.getenv("ANTHROPIC_API_KEY")),
        "google": bool(os.getenv("GOOGLE_API_KEY")),
        "cohere": bool(os.getenv("COHERE_API_KEY")),
        "ollama": check_ollama_availability(),
    }
