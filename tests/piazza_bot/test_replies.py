"""Draft, approve, post: the real piazza_api client against a local stand-in."""

import threading
from types import SimpleNamespace

import piazza_api.rpc
import pytest

from src.dashboard.llm import RAGConfig
from src.piazza_bot import __main__ as cli
from src.piazza_bot.bot import rag_handler
from src.piazza_bot.drafts import DraftQueue
from src.piazza_bot.profile import Profile
from tests.stub_piazza import INSTRUCTOR, StubPiazza, question

OFFICE_HOURS = question(1, "Office hours?", "<p>When are <b>office hours</b>?</p>")


class FakeChain:
    """Stands in for LlmChain: known questions have an answer."""

    def __init__(self):
        self.asked = []

    def answer_once(self, text):
        self.asked.append(text)
        if "office hours" not in text.lower():
            return SimpleNamespace(answer="not here", sources=[], found=False)
        source = SimpleNamespace(source="syllabus.pdf", page=2)
        return SimpleNamespace(
            answer="Tuesday, 14:00 & later", sources=[source, source], found=True
        )


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)


@pytest.fixture
def piazza(monkeypatch):
    with StubPiazza([OFFICE_HOURS | {"children": []}]) as server:
        real_init = piazza_api.rpc.PiazzaRPC.__init__

        def init(self, network_id=None):
            real_init(self, network_id)
            self.base_api_urls = {"logic": server.url, "main": server.url}

        monkeypatch.setattr(piazza_api.rpc.PiazzaRPC, "__init__", init)
        monkeypatch.setenv("PIAZZA_EMAIL", "ta@example.edu")
        monkeypatch.setenv("PIAZZA_PASSWORD", "not-a-password")
        monkeypatch.setenv("PIAZZA_COURSE_ID", "course_1")
        monkeypatch.delenv("PIAZZA_POST_ENABLED", raising=False)
        yield server


@pytest.fixture
def queue(tmp_path):
    return DraftQueue(tmp_path / "drafts.db")


@pytest.fixture
def chain():
    return FakeChain()


@pytest.fixture
def bot(piazza, queue, chain):
    bot = Profile().bot(queue)
    bot.register_post_handler(rag_handler(chain))
    return bot


@pytest.fixture
def approved(bot, queue):
    """One approved draft, not posted yet."""
    bot.draft_replies()
    (draft,) = queue.list("pending")
    queue.approve(draft.id, draft.reply)
    return draft


class TestDrafting:
    def test_draft_has_the_answer_and_its_sources(self, bot, queue, piazza, chain):
        assert bot.draft_replies() == 1

        (draft,) = queue.list("pending")
        assert chain.asked == ["Office hours?\nWhen are office hours ?"]
        assert draft.post_id == 1
        assert draft.reply == (
            "Tuesday, 14:00 & later\n\nSources: syllabus.pdf, page 2"
        )
        assert draft.sources == ["syllabus.pdf, page 2"]
        assert piazza.written == []

    def test_drafting_posts_nothing_even_with_posting_on(
        self, bot, piazza, monkeypatch
    ):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")

        bot.draft_replies()
        bot.post_approved()

        assert piazza.written == []

    def test_a_post_is_drafted_once(self, bot, queue, chain):
        bot.draft_replies()

        assert bot.draft_replies() == 0
        assert len(chain.asked) == 1
        assert len(queue.list("pending")) == 1

    def test_question_the_material_does_not_cover_gets_an_empty_draft(
        self, bot, queue, piazza
    ):
        piazza.posts = {2: question(2, "Parking", "Where can I park?")}

        bot.draft_replies()

        (draft,) = queue.list("pending")
        assert draft.reply == ""
        with pytest.raises(ValueError):
            queue.approve(draft.id, draft.reply)

    def test_only_open_questions_are_drafted(self, bot, chain, piazza):
        answered = [{"type": "i_answer", "history": [{"uid": "another_ta"}]}]
        mine = [{"type": "followup", "uid": INSTRUCTOR}]
        text = ("office hours", "office hours")
        piazza.posts = {
            2: question(2, *text, type="note"),
            3: question(3, *text, children=answered),
            4: question(4, *text, children=mine),
            5: question(5, *text, config={"is_announcement": 1}),
            6: question(6, *text, children=[{"type": "s_answer", "history": []}]),
        }

        assert bot.draft_replies() == 1
        assert bot.queue.has("course_1", 6)

    def test_failed_model_call_queues_nothing(self, bot, queue, chain, monkeypatch):
        def fail(text):
            raise RuntimeError("no such model")

        monkeypatch.setattr(chain, "answer_once", fail)

        with pytest.raises(RuntimeError):
            bot.draft_replies()
        assert not queue.has("course_1", 1)


class TestPosting:
    def test_off_by_default(self, bot, approved, queue, piazza):
        (result,) = bot.post_approved()

        assert result.outcome == "dry run"
        assert piazza.written == []
        assert [d.id for d in queue.list("approved")] == [approved.id]

    def test_dry_run_wins_over_the_switch(self, bot, approved, piazza, monkeypatch):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")

        assert bot.post_approved(dry_run=True)[0].outcome == "dry run"
        assert piazza.written == []

    def test_pending_and_rejected_drafts_never_post(
        self, bot, queue, piazza, monkeypatch
    ):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        piazza.posts[2] = question(2, "office hours", "again")
        bot.draft_replies()
        queue.reject(queue.list("pending")[0].id)

        assert bot.post_approved() == []
        assert piazza.written == []

    def test_the_edited_text_is_posted_once(self, bot, queue, piazza, monkeypatch):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        bot.draft_replies()
        (draft,) = queue.list("pending")
        queue.approve(draft.id, "Tuesday <2pm>\nroom 204\n\nSee the syllabus.")

        assert [r.outcome for r in bot.post_approved()] == ["posted"]
        assert bot.post_approved() == []

        (sent,) = piazza.written
        assert sent["type"] == "i_answer"
        assert sent["cid"] == "cid1"
        assert sent["content"] == (
            "<p>Tuesday &lt;2pm&gt;<br>room 204</p><p>See the syllabus.</p>"
        )
        # Both what the bot wrote and what went out are kept.
        (posted,) = queue.list("posted")
        assert posted.draft.startswith("Tuesday, 14:00")
        assert posted.reply.startswith("Tuesday <2pm>")

    def test_a_posted_draft_cannot_be_approved_or_sent_again(
        self, bot, approved, queue, piazza, monkeypatch
    ):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        bot.post_approved()

        assert not queue.approve(approved.id, "again")
        assert not queue.claim(approved.id)
        assert not queue.allow_retry(approved.id)
        assert bot.draft_replies() == 0

    def test_lost_connection_is_not_retried(
        self, bot, approved, queue, piazza, monkeypatch
    ):
        """Piazza took the reply but we never heard back."""
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        piazza.drop_replies = True

        assert bot.post_approved()[0].outcome == "unsure"
        assert bot.post_approved() == []

        assert len(piazza.written) == 1
        assert queue.list("unsure")[0].note

    def test_crash_while_posting_is_not_retried(
        self, bot, approved, queue, piazza, monkeypatch
    ):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        queue.claim(approved.id)  # and then the process died

        assert bot.post_approved() == []
        assert piazza.written == []

        # A person looked and it is not on Piazza.
        assert queue.allow_retry(approved.id)
        assert bot.post_approved()[0].outcome == "posted"

    def test_question_answered_meanwhile_is_left_alone(
        self, bot, approved, queue, piazza, monkeypatch
    ):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        piazza.posts[1]["children"] = [
            {"type": "i_answer", "history": [{"uid": "another_ta"}]}
        ]

        assert bot.post_approved()[0].outcome == "already answered"
        assert piazza.written == []
        assert queue.list("rejected")[0].note == "Already answered on Piazza"

    def test_unreachable_piazza_keeps_the_approval(
        self, bot, approved, queue, piazza, monkeypatch
    ):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        piazza.handle = lambda method, params: None

        assert bot.post_approved()[0].outcome == "not reached"
        assert len(queue.list("approved")) == 1

    @pytest.mark.parametrize("dry_run", [False, True])
    def test_reply_approved_for_another_course_is_not_posted(
        self, approved, queue, piazza, monkeypatch, dry_run
    ):
        """Post numbers start again in every course, so @1 exists here too."""
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        monkeypatch.setenv("PIAZZA_COURSE_ID", "next_semester")

        (result,) = Profile().bot(queue).post_approved(dry_run=dry_run)

        assert result.outcome == "other course"
        assert piazza.written == []
        assert [d.id for d in queue.list("approved")] == [approved.id]

    def test_two_processes_send_one_reply(self, approved, queue):
        """Many claims at once, each on its own connection; one wins."""
        start = threading.Barrier(8)
        wins = []

        def claim():
            start.wait()
            wins.append(DraftQueue(queue.path).claim(approved.id))

        threads = [threading.Thread(target=claim) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert sorted(wins) == [False] * 7 + [True]


class TestCommandLine:
    @pytest.fixture(autouse=True)
    def setup(self, piazza, queue, chain, monkeypatch):
        monkeypatch.setattr(cli, "DraftQueue", lambda: queue)
        monkeypatch.setattr("src.dashboard.llm.LlmChain", lambda: chain)

    def test_draft_then_post_is_a_dry_run(self, queue, piazza, capsys):
        cli.main(["draft"])
        (draft,) = queue.list("pending")
        queue.approve(draft.id, draft.reply)
        cli.main(["post"])

        output = capsys.readouterr().out
        assert "1 new draft(s). Nothing was posted." in output
        assert "@1: dry run" in output
        assert "PIAZZA_POST_ENABLED=true" in output
        assert piazza.written == []

    def test_post_when_switched_on(self, queue, piazza, capsys, monkeypatch):
        monkeypatch.setenv("PIAZZA_POST_ENABLED", "true")
        cli.main(["draft"])
        (draft,) = queue.list("pending")
        queue.approve(draft.id, draft.reply)
        cli.main(["post"])

        assert "@1: posted" in capsys.readouterr().out
        assert len(piazza.written) == 1

    def test_export(self, piazza, capsys, tmp_path, monkeypatch):
        monkeypatch.setattr("src.piazza_bot.bot.DATA_DIR", tmp_path)

        cli.main(["export"])

        assert "Sam" in (tmp_path / "posts.csv").read_text()


def test_real_pipeline_writes_the_draft(piazza, queue, tmp_path, monkeypatch):
    """Piazza question in, draft with a source out, through the real LlmChain."""
    from src.dashboard.llm import LlmChain
    from tests.stub_llm import StubServer

    course = tmp_path / "course"
    course.mkdir()
    (course / "syllabus.md").write_text("Office hours are on Tuesday in room 204.")
    with StubServer() as stub:
        for name, value in stub.env().items():
            monkeypatch.setenv(name, value)
        config = RAGConfig(
            use_reranker=False, use_query_expansion=False, similarity_threshold=0.15
        )
        bot = Profile().bot(queue)
        bot.register_post_handler(rag_handler(LlmChain(config, data_dir=course)))
        bot.draft_replies()

    (draft,) = queue.list("pending")
    assert draft.reply == (
        "Office hours are on Tuesday in room 204.\n\nSources: syllabus.md"
    )
