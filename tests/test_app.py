"""The Streamlit pages, run by Streamlit's own test runner.

Models are the stub server's; the course folder is a temporary one.
"""

import shutil
from pathlib import Path

import pytest
import streamlit as st
import yaml
from streamlit.testing.v1 import AppTest

from src.piazza_bot.drafts import DraftQueue
from tests.stub_llm import StubServer

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "src/dashboard/pages").glob("*.py"))


@pytest.fixture
def stub(monkeypatch):
    with StubServer() as server:
        for name, value in server.env().items():
            monkeypatch.setenv(name, value)
        yield server


@pytest.fixture(autouse=True)
def course(tmp_path, monkeypatch):
    """The sample course in a temporary data folder, with the login off."""
    data = tmp_path / "data"
    shutil.copytree(ROOT / "data/sample", data / "sample")
    for target in ("paths", "dashboard.llm", "piazza_bot.bot"):
        monkeypatch.setattr(f"src.{target}.DATA_DIR", data)
    monkeypatch.setattr("src.piazza_bot.drafts.QUEUE_PATH", data / "drafts.db")
    monkeypatch.setattr("src.dashboard.ui.CONFIG_PATH", tmp_path / "config.yaml")
    monkeypatch.setenv("TALKER_ALLOW_NO_AUTH", "true")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.15")
    monkeypatch.setenv("CHUNK_SIZE", "200")
    monkeypatch.setenv("CHUNK_OVERLAP", "0")
    monkeypatch.delenv("PIAZZA_POST_ENABLED", raising=False)
    # Its weights are a download; the pipeline tests cover reranking.
    monkeypatch.setattr("src.dashboard.llm.RAGConfig.use_reranker", False)
    st.cache_data.clear()
    return data


def open_page(name: str) -> AppTest:
    (path,) = (p for p in PAGES if name in p.name)
    app = AppTest.from_file(str(path), default_timeout=60).run()
    assert not app.exception, app.exception[0].value
    return app


def text_of(app: AppTest) -> str:
    parts = [*app.markdown, *app.text, *app.caption, *app.info, *app.warning]
    return "\n".join(str(p.value) for p in [*parts, *app.error, *app.success])


class TestLogin:
    @pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
    def test_every_page_needs_a_login(self, page, monkeypatch):
        monkeypatch.setenv("TALKER_ALLOW_NO_AUTH", "false")

        app = AppTest.from_file(str(page), default_timeout=60).run()

        assert "sign in on the Home page" in app.warning[0].value
        assert not app.button and not app.title

    def test_login_switch_does_nothing_once_there_is_a_config(self, tmp_path):
        shutil.copy(ROOT / "config.example.yaml", tmp_path / "config.yaml")

        app = AppTest.from_file(str(PAGES[0]), default_timeout=60).run()

        assert "sign in" in app.warning[0].value

    def test_example_config_signs_in(self, tmp_path):
        shutil.copy(ROOT / "config.example.yaml", tmp_path / "config.yaml")
        users = yaml.safe_load((tmp_path / "config.yaml").read_text())["credentials"]
        ((username, user),) = users["usernames"].items()

        app = AppTest.from_file(str(ROOT / "src/dashboard/Home.py"), default_timeout=60)
        app.run()
        assert not app.exception
        app.text_input[0].input(username)
        app.text_input[1].input("wrong")
        app.button[0].click().run()
        assert "incorrect" in app.error[0].value

        app.text_input[0].input(username)
        app.text_input[1].input(user["password"])
        app.button[0].click().run()
        assert app.session_state["authentication_status"]
        assert "Course files: 2" in text_of(app)


class TestPages:
    @pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
    def test_opens(self, stub, page):
        open_page(page.name)

    @pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
    def test_opens_without_any_key(self, page, monkeypatch):
        for name in ("OPENAI", "ANTHROPIC", "GOOGLE", "COHERE"):
            monkeypatch.delenv(f"{name}_API_KEY", raising=False)
        open_page(page.name)

    def test_home_without_login(self):
        app = AppTest.from_file(str(ROOT / "src/dashboard/Home.py"), default_timeout=60)
        app.run()
        assert not app.exception
        assert "Running without a login" in text_of(app)


class TestChat:
    def test_question_answer_sources_and_usage(self, stub):
        app = open_page("Test")
        app.chat_input[0].set_value("What is the late policy?").run()

        assert not app.exception
        assert "10% per day" in text_of(app)
        assert any("syllabus.md" in e.label for e in app.expander)
        summary = app.session_state.llm_chain.token_tracker.get_summary()
        assert summary["total_calls"] == 1
        assert f"{summary['total_tokens']} tokens" in text_of(app)
        assert "Calls: 1" in text_of(app)

    def test_example_button_is_answered(self, stub):
        app = open_page("Test")
        app.button[0].click().run()

        assert [m["role"] for m in app.session_state.messages] == ["user", "assistant"]

    def test_not_in_the_material(self, stub):
        app = open_page("Test")
        app.chat_input[0].set_value("Who won the championship?").run()

        assert "couldn't find this in the course materials" in text_of(app)
        assert "No model call was needed" in text_of(app)
        assert not app.expander

    def test_clear_chat_also_clears_the_memory(self, stub):
        app = open_page("Test")
        app.chat_input[0].set_value("What is the late policy?").run()
        [clear] = [b for b in app.button if b.label == "Clear Chat"]
        clear.click().run()

        assert app.session_state.messages == []
        assert app.session_state.llm_chain.memory.chat_memory.messages == []

    def test_unknown_price_is_shown_as_unknown(self, stub, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "brand-new-model")
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        app = open_page("Test")
        app.chat_input[0].set_value("What is the late policy?").run()

        assert "cost unknown" in text_of(app)
        assert "Cost: unknown" in text_of(app)


class TestSettings:
    def apply(self, app):
        [button] = [b for b in app.button if b.label == "Apply Changes"]
        button.click().run()
        assert not app.exception
        assert "applied" in app.success[-1].value

    def test_every_offered_model_can_be_chosen_and_answers(self, stub):
        app = open_page("Settings")
        for provider in app.selectbox[0].options:
            app.selectbox[0].select(provider).run()
            model = app.selectbox[1].options[0]
            app.selectbox[1].select(model).run()
            self.apply(app)
            chain = app.session_state.llm_chain
            assert chain.config.llm_model == model
            assert "10% per day" in chain.answer_once("What is the late policy?").answer

    def test_another_model_by_name(self, stub):
        app = open_page("Settings")
        app.selectbox[1].select("Another model...").run()
        app.text_input[0].input("brand-new-model").run()
        self.apply(app)

        config = app.session_state.llm_chain.config.provider_config
        assert (config.llm_model, config.llm_provider) == ("brand-new-model", "openai")

    def test_changing_embeddings_rebuilds_and_still_answers(self, stub):
        app = open_page("Settings")
        [provider] = [s for s in app.selectbox if s.label == "Embedding Provider"]
        provider.select("Cohere").run()
        self.apply(app)

        assert stub.requests[-1][0] == "/v1/embed"
        answer = app.session_state.llm_chain.answer_once("What is the late policy?")
        assert "10% per day" in answer.answer


class TestReplies:
    @pytest.fixture
    def queue(self):
        queue = DraftQueue()
        queue.add("c", 7, "When are office hours?", "Tuesday.", ["syllabus.md"])
        queue.add("c", 8, "Where can I park?", "", [])
        return queue

    def test_edit_and_approve(self, queue):
        app = open_page("Piazza")
        app.text_area[0].input("Tuesday, room 204.").run()
        app.button(key="approve_1").click().run()

        (draft,) = queue.list("approved")
        assert (draft.draft, draft.reply) == ("Tuesday.", "Tuesday, room 204.")
        assert "Dry run" in app.info[0].value
        [post] = [b for b in app.button if b.label == "Post approved replies"]
        assert post.disabled

    def test_empty_reply_cannot_be_approved(self, queue):
        app = open_page("Piazza")
        app.button(key="approve_2").click().run()

        assert "Write a reply" in app.error[0].value
        assert queue.list("approved") == []

    def test_reject(self, queue):
        app = open_page("Piazza")
        app.button(key="reject_1").click().run()

        assert [d.post_id for d in queue.list("rejected")] == [7]

    def test_missing_piazza_login_is_explained(self, stub, monkeypatch):
        monkeypatch.setenv("PIAZZA_EMAIL", "")
        app = open_page("Piazza")
        app.button[0].click().run()

        assert "Missing Piazza credentials" in app.error[0].value


class TestEvaluation:
    def test_judge_calls_are_counted(self, stub):
        app = open_page("Evaluation")
        [run] = [b for b in app.button if "Run Quick" in b.label]
        run.click().run()

        assert not app.exception, app.exception[0].value
        assert app.session_state.evaluation_results.results
        summary = app.session_state.llm_chain.token_tracker.get_summary()
        # 3 to 10 questions with 5 judge calls each, plus the answers.
        assert summary["total_calls"] > 15
