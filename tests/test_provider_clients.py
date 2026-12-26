"""Every provider the settings offer, through its real client library.

The libraries talk HTTP to tests/stub_llm.py, so these tests cover what we
send, what we read back and how usage is counted. They do not show that a
provider's live service accepts the request.
"""

from dataclasses import replace

import pytest

from src.dashboard.providers import (
    EMBEDDING_MODELS,
    LLM_MODELS,
    EmbeddingFactory,
    EmbeddingProvider,
    LLMFactory,
    LLMProvider,
    ProviderConfig,
    TokenTracker,
    UsageRecorder,
    get_available_ollama_models,
    validate_api_keys,
)
from tests.stub_llm import StubServer

CHAT_PATHS = {
    LLMProvider.OPENAI: "/v1/chat/completions",
    LLMProvider.ANTHROPIC: "/v1/messages",
    LLMProvider.GOOGLE: "/v1beta/models/{model}:generateContent",
    LLMProvider.COHERE: "/v2/chat",
    LLMProvider.OLLAMA: "/api/chat",
}
EMBEDDING_PATHS = {
    EmbeddingProvider.OPENAI: "/v1/embeddings",
    EmbeddingProvider.COHERE: "/v1/embed",
    EmbeddingProvider.OLLAMA: "/api/embed",
}


@pytest.fixture
def stub(monkeypatch):
    with StubServer() as server:
        for name, value in server.env().items():
            monkeypatch.setenv(name, value)
        yield server


@pytest.mark.parametrize("model", LLM_MODELS)
def test_chat_model_replies_and_is_counted(stub, model):
    info = LLM_MODELS[model]
    config = ProviderConfig(llm_model=model, ollama_base_url=stub.url)
    tracker = TokenTracker()
    stub.reply = lambda prompt: "four words of reply"

    llm = LLMFactory.create(config, callbacks=[UsageRecorder(tracker, info)])
    message = llm.invoke("three word question")

    path, body = stub.requests[-1]
    assert path.split("?")[0] == CHAT_PATHS[info.provider].format(model=model)
    assert "three word question" in str(body)
    assert message.text == "four words of reply"

    (call,) = tracker.calls
    assert (call["model"], call["input_tokens"], call["output_tokens"]) == (model, 3, 4)
    if info.input_cost_per_1k is None:
        assert call["cost"] is None
    else:
        assert call["cost"] == pytest.approx(
            (3 * info.input_cost_per_1k + 4 * info.output_cost_per_1k) / 1000
        )


def test_every_provider_has_a_model():
    assert {m.provider for m in LLM_MODELS.values()} == set(LLMProvider)
    assert {m.provider for m in EMBEDDING_MODELS.values()} == set(EmbeddingProvider)


@pytest.mark.parametrize("model", LLM_MODELS)
def test_temperature_is_sent_only_where_it_is_accepted(stub, model):
    config = ProviderConfig(llm_model=model, ollama_base_url=stub.url, temperature=0.4)

    LLMFactory.create(config).invoke("hello")

    body = stub.requests[-1][1]
    local_or_cohere = LLM_MODELS[model].provider in (
        LLMProvider.OLLAMA,
        LLMProvider.COHERE,
    )
    assert ("temperature" in str(body)) == local_or_cohere


@pytest.mark.parametrize(
    "model", [n for n, e in EMBEDDING_MODELS.items() if e.provider in EMBEDDING_PATHS]
)
def test_hosted_and_ollama_embeddings(stub, model):
    info = EMBEDDING_MODELS[model]
    config = ProviderConfig(embedding_model=model, ollama_base_url=stub.url)

    client = EmbeddingFactory.create(config)
    a, b, c = client.embed_documents(["ridge penalty", "ridge penalty", "office hours"])

    assert stub.requests[-1][0] == EMBEDDING_PATHS[info.provider]
    assert stub.requests[-1][1]["model"] == model
    assert a == b != c
    assert client.embed_query("ridge penalty") == pytest.approx(a)


def test_huggingface_embeddings_run_a_real_local_model(tmp_path, monkeypatch):
    """The weights are random and tiny; loading and encoding are the real thing."""
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizer

    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "ridge", "office"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocabulary))
    bert = tmp_path / "bert"
    BertTokenizer(str(tmp_path / "vocab.txt")).save_pretrained(bert)
    BertModel(
        BertConfig(
            vocab_size=len(vocabulary),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
        )
    ).save_pretrained(bert)
    word_model = models.Transformer(str(bert))
    pooling = models.Pooling(16)
    local = tmp_path / "model"
    SentenceTransformer(modules=[word_model, pooling]).save(str(local))

    model = "BAAI/bge-small-en-v1.5"
    info = replace(EMBEDDING_MODELS[model], name=str(local))
    monkeypatch.setitem(EMBEDDING_MODELS, model, info)
    client = EmbeddingFactory.create(ProviderConfig(embedding_model=model))

    vector = client.embed_query("ridge")
    assert len(vector) == 16
    assert sum(v * v for v in vector) == pytest.approx(1.0, abs=1e-5)


def test_unlisted_model_works_with_its_provider_named_and_unknown_cost(stub):
    config = ProviderConfig(llm_model="brand-new-model", llm_provider="anthropic")
    tracker = TokenTracker()

    LLMFactory.create(
        config, callbacks=[UsageRecorder(tracker, config.get_llm_info())]
    ).invoke("hello there")

    assert stub.requests[-1][1]["model"] == "brand-new-model"
    assert tracker.calls[0]["input_tokens"] == 2
    assert tracker.calls[0]["cost"] is None
    assert tracker.get_summary()["calls_without_cost"] == 1


def test_unlisted_ollama_model_is_free():
    config = ProviderConfig(llm_model="my-course-model", llm_provider="ollama")

    assert config.get_llm_info().input_cost_per_1k == 0.0


def test_unlisted_model_without_a_provider_is_refused():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        ProviderConfig(llm_model="brand-new-model").get_llm_info()
    with pytest.raises(ValueError, match="Unknown embedding model"):
        ProviderConfig(embedding_model="nope").get_embedding_info()


def test_ollama_is_looked_up_at_the_configured_address(stub):
    assert validate_api_keys()["ollama"]
    assert "my-course-model" in get_available_ollama_models()
