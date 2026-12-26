"""Questions through the real pipeline.

Real document loading, Chroma, BM25, LangChain and provider clients; only the
model behind the HTTP API is a stub (tests/stub_llm.py), and the cross-encoder
is a word-overlap stand-in because its weights are a download.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_pdf import PdfPages

from src.dashboard.llm import NOT_FOUND, LlmChain, RAGConfig
from src.dashboard.providers import ProviderConfig
from tests.stub_llm import StubServer, words

SYLLABUS = """# Syllabus

Office hours are on Tuesday from 14:00 to 16:00 in room 204.

Late homework loses 10 percent per day for up to three days.
"""
LECTURE = """# Regression

Gradient descent updates the weights in small steps along the negative gradient.

Ridge regression adds a squared penalty on the weights to reduce overfitting.
"""


class OverlapCrossEncoder:
    """Scores a pair by shared words, on the same 0..1 scale as the real model."""

    def __init__(self, *args, **kwargs):
        self.calls = []

    def predict(self, pairs, **kwargs):
        self.calls.append(pairs)
        return np.array(
            [
                len(set(words(q)) & set(words(d))) / (len(set(words(q))) or 1)
                for q, d in pairs
            ]
        )


@pytest.fixture
def stub(monkeypatch):
    with StubServer() as server:
        for name, value in server.env().items():
            monkeypatch.setenv(name, value)
        yield server


@pytest.fixture
def course(tmp_path):
    (tmp_path / "syllabus.md").write_text(SYLLABUS)
    (tmp_path / "regression.md").write_text(LECTURE)
    return tmp_path


@pytest.fixture
def cross_encoder(monkeypatch):
    fake = OverlapCrossEncoder()
    monkeypatch.setattr("sentence_transformers.CrossEncoder", lambda *a, **k: fake)
    return fake


def make_chain(course, **options) -> LlmChain:
    options = {
        "use_reranker": False,
        "use_query_expansion": False,
        "chunk_size": 120,
        "chunk_overlap": 0,
        "similarity_threshold": 0.15,
        **options,
    }
    return LlmChain(
        RAGConfig(provider_config=ProviderConfig(), **options), data_dir=course
    )


class TestAnswering:
    def test_answer_comes_from_the_documents_with_its_source(self, stub, course):
        response = make_chain(course).get_structured_response("When are office hours?")

        assert "Tuesday from 14:00 to 16:00" in response.answer
        assert response.found
        assert response.sources[0].source == "syllabus.md"
        assert "Tuesday from 14:00" in response.sources[0].content

    def test_retrieved_text_is_in_the_prompt(self, stub, course):
        make_chain(course).get_structured_response("When are office hours?")

        assert "room 204" in stub.prompts()[-1]

    def test_source_found_both_ways_keeps_its_similarity(self, stub, course):
        response = make_chain(course).get_structured_response("When are office hours?")

        assert response.sources[0].relevance_score > 0.15
        assert response.confidence > 0.15

    def test_pdf_source_names_the_page(self, stub, course):
        plt.rcParams["pdf.fonttype"] = 42
        with PdfPages(course / "slides.pdf") as pdf:
            for text in ("Welcome everybody", "Pruning removes branches"):
                figure = plt.figure()
                figure.text(0.1, 0.5, text)
                pdf.savefig(figure)
                plt.close(figure)

        response = make_chain(course).get_structured_response("What is pruning?")

        assert "Pruning removes branches" in response.answer
        assert (response.sources[0].source, response.sources[0].page) == (
            "slides.pdf",
            2,
        )

    def test_follow_up_uses_the_earlier_question(self, stub, course):
        chain = make_chain(course)
        chain.get_structured_response("When are office hours?")

        response = chain.get_structured_response("And in which room?")

        assert "room 204" in response.answer
        assert response.sources[0].source == "syllabus.md"
        # The rewrite saw the first question and answer.
        assert "Human: When are office hours?" in stub.prompts()[-2]

    def test_clearing_the_conversation_forgets_it(self, stub, course):
        chain = make_chain(course)
        chain.get_structured_response("When are office hours?")
        chain.clear_history()
        before = len(stub.prompts())

        chain.get_structured_response("How does gradient descent work?")

        # No history, so no rewrite call: just the answer.
        assert len(stub.prompts()) == before + 1

    def test_answer_once_leaves_no_trace_in_the_conversation(self, stub, course):
        chain = make_chain(course)
        chain.answer_once("When are office hours?")
        before = len(stub.prompts())

        chain.answer_once("How does gradient descent work?")

        assert len(stub.prompts()) == before + 1

    def test_unrelated_question_is_not_found_and_costs_nothing(self, stub, course):
        response = make_chain(course).get_structured_response(
            "Who won the football championship?"
        )

        assert response.answer == NOT_FOUND
        assert not response.found
        assert response.sources == []
        assert stub.prompts() == []
        assert response.tokens_used == 0

    def test_model_saying_not_found_hides_the_sources(self, stub, course):
        stub.reply = (
            lambda prompt: "I couldn’t find this in the course materials. Sorry!"
        )

        response = make_chain(course).get_structured_response("When are office hours?")

        assert not response.found
        assert response.sources == []

    def test_provider_failure_is_reported_and_raised(self, stub, course):
        chain = make_chain(course)
        stub.fail_with = 400

        assert "error" in chain.get_structured_response("When are office hours?").answer
        with pytest.raises(Exception, match="stub failure"):
            chain.answer_once("When are office hours?")


class TestOrder:
    def test_expand_retrieve_rerank_generate(self, stub, course, cross_encoder):
        chain = make_chain(course, use_query_expansion=True, use_reranker=True)

        response = chain.get_structured_response("How does ridge regression work?")

        expansion, answer = stub.prompts()
        assert "alternative phrasings" in expansion
        assert "Context from course materials" in answer
        # Reranking ran once, on the candidates, before the answer was written.
        assert len(cross_encoder.calls) == 1
        assert "Ridge regression adds" in response.answer

    def test_reranker_decides_what_the_model_reads(self, stub, course, monkeypatch):
        class PrefersLateHomework(OverlapCrossEncoder):
            def predict(self, pairs, **kwargs):
                return np.array([0.9 if "Late" in d else 0.2 for _, d in pairs])

        monkeypatch.setattr(
            "sentence_transformers.CrossEncoder", lambda *a, **k: PrefersLateHomework()
        )
        chain = make_chain(course, use_reranker=True, final_k=1)

        response = chain.get_structured_response("office hours homework")

        assert [s.content for s in response.sources] == [
            "Late homework loses 10 percent per day for up to three days."
        ]
        assert "Late homework" in stub.prompts()[-1]
        assert "room 204" not in stub.prompts()[-1]

    def test_rerank_cutoff_can_reject_everything(self, stub, course, monkeypatch):
        class RejectsAll(OverlapCrossEncoder):
            def predict(self, pairs, **kwargs):
                return np.zeros(len(pairs))

        monkeypatch.setattr(
            "sentence_transformers.CrossEncoder", lambda *a, **k: RejectsAll()
        )
        chain = make_chain(course, use_reranker=True, min_rerank_score=0.01)

        assert not chain.get_structured_response("When are office hours?").found

    def test_expanded_queries_reach_the_search(self, stub, course):
        stub.reply = lambda prompt: (
            "When are office hours?" if "alternative phrasings" in prompt else "ok"
        )
        question = "Professor availability?"

        plain = make_chain(course)
        expanded = make_chain(course, use_query_expansion=True)

        assert plain.retrieve(question) == []
        assert "Office hours" in expanded.retrieve(question)[0].page_content

    def test_expansion_strips_list_markers(self, stub, course):
        chain = make_chain(course, use_query_expansion=True)

        assert chain._expand_query("ridge regression") == [
            "ridge regression",
            "ridge regression explained",
            "ridge regression definition",
            "ridge regression rule",
        ]

    def test_failed_expansion_falls_back_to_the_question(self, stub, course):
        chain = make_chain(course, use_query_expansion=True)
        stub.fail_with = 400

        assert chain._expand_query("ridge regression") == ["ridge regression"]

    def test_keyword_search_ignores_case_and_punctuation(self, stub, course):
        chain = make_chain(course, similarity_threshold=0.0, bm25_weight=1.0)

        assert "Ridge" in chain.retrieve("RIDGE?")[0].page_content


class TestUsage:
    def test_every_call_of_a_question_is_counted(self, stub, course):
        chain = make_chain(course, use_query_expansion=True)
        chain.get_structured_response("When are office hours?")
        first = chain.token_tracker.get_summary()
        response = chain.get_structured_response("And in which room?")
        total = chain.token_tracker.get_summary()

        # expand + answer, then rewrite + expand + answer
        assert first["total_calls"] == 2
        assert total["total_calls"] == 5
        used = total["by_model"][chain.config.llm_model]
        assert used["input_tokens"] + used["output_tokens"] == (
            first["total_tokens"] + response.tokens_used
        )
        assert response.cost == pytest.approx(total["total_cost"] - first["total_cost"])
        assert response.cost > 0

    def test_counts_are_the_providers_own(self, stub, course):
        chain = make_chain(course)
        stub.reply = lambda prompt: "one two three"

        chain.get_structured_response("When are office hours?")

        used = chain.token_tracker.get_summary()["by_model"][chain.config.llm_model]
        prompt = stub.requests[-1][1]["messages"][0]["content"]
        assert used["output_tokens"] == 3
        assert used["input_tokens"] == len(prompt.split())

    def test_missing_usage_is_unknown_not_zero(self, stub, course):
        stub.report_usage = False
        chain = make_chain(course)

        response = chain.get_structured_response("When are office hours?")

        assert response.cost is None
        assert response.tokens_used is None


class TestIndex:
    def test_reopened_index_gives_the_same_answer(self, stub, course):
        make_chain(course).get_structured_response("When are office hours?")
        embeds = len(stub.requests)

        chain = make_chain(course)
        assert len(stub.requests) == embeds, "the index was rebuilt"
        assert "Tuesday" in chain.get_structured_response("office hours?").answer

    def test_rebuild_twice_picks_up_new_files(self, stub, course):
        chain = make_chain(course)
        (course / "trees.md").write_text("Pruning removes branches from a tree.")
        assert chain.index_is_stale()

        assert chain.rebuild_index()
        assert chain.rebuild_index()

        assert not chain.index_is_stale()
        assert "Pruning" in chain.get_structured_response("What is pruning?").answer

    def test_chunk_size_change_takes_effect(self, stub, course):
        chain = make_chain(course)
        small = len(chain.documents)
        chain.config.chunk_size = 1000

        assert chain.switch_provider(llm_model=chain.config.llm_model)

        assert len(chain.documents) < small

    def test_chunks_have_their_own_ids(self, stub, course):
        ids = [d.metadata["chunk_id"] for d in make_chain(course).documents]

        assert len(set(ids)) == len(ids) > 2

    def test_student_posts_are_not_course_material(self, stub, course):
        (course / "posts.csv").write_text("username,content\nAlex,office hours when?\n")
        chain = make_chain(course)

        assert "posts.csv" not in {d.metadata["source_file"] for d in chain.documents}

    def test_index_failure_is_not_reported_as_missing_documents(self, stub, course):
        stub.fail_with = 400
        chain = make_chain(course)

        answer = chain.get_structured_response("When are office hours?").answer

        assert "could not be built" in answer
        assert "stub failure" in answer

    def test_missing_key_does_not_stop_the_app_from_starting(self, course, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        chain = make_chain(course)

        assert "OPENAI_API_KEY" in chain.get_response("When are office hours?")


class TestSettingsFromEnvironment:
    def test_documented_variables_are_read(self, monkeypatch):
        for name, value in {
            "LLM_MODEL": "llama3.1:8b",
            "EMBEDDING_MODEL": "nomic-embed-text",
            "OLLAMA_BASE_URL": "http://ollama:1",
            "CHUNK_SIZE": "400",
            "CHUNK_OVERLAP": "40",
            "INITIAL_K": "9",
            "FINAL_K": "2",
            "BM25_WEIGHT": "0.5",
            "SIMILARITY_THRESHOLD": "0.2",
            "USE_RERANKER": "false",
            "USE_QUERY_EXPANSION": "true",
        }.items():
            monkeypatch.setenv(name, value)

        config = RAGConfig.from_env()

        assert config.llm_model == "llama3.1:8b"
        assert config.embedding_model == "nomic-embed-text"
        assert config.provider_config.ollama_base_url == "http://ollama:1"
        assert (config.chunk_size, config.chunk_overlap) == (400, 40)
        assert (config.initial_k, config.final_k) == (9, 2)
        assert (config.bm25_weight, config.semantic_weight) == (0.5, 0.5)
        assert config.similarity_threshold == 0.2
        assert (config.use_reranker, config.use_query_expansion) == (False, True)
