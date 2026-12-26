"""The measurement in eval/ counts what it says it counts."""

import json

import pytest
from langchain_core.documents import Document

from eval.retrieval import EXPANSIONS, HERE, KS, rank_of, summarize


def test_rank_is_the_first_chunk_with_the_evidence():
    documents = [Document(page_content=text) for text in ("a b", "c d", "c d e")]

    assert rank_of("c d", documents) == 2
    assert rank_of("x", documents) is None


def test_hit_rate_and_mrr():
    scores = summarize([1, 2, 5, None])

    assert KS == (1, 3, 5)
    assert scores["hit@1"] == 0.25
    assert scores["hit@3"] == 0.5
    assert scores["hit@5"] == 0.75
    assert scores["MRR"] == pytest.approx((1 + 1 / 2 + 1 / 5) / 4)


def test_every_question_has_one_evidence_sentence_and_an_expansion():
    questions = json.loads((HERE / "questions.json").read_text())
    expansions = json.loads(EXPANSIONS.read_text())["expansions"]

    assert set(expansions) == {q["question"] for q in questions}
    for question in questions:
        if question["evidence"]:
            text = (HERE / "course" / question["file"]).read_text()
            assert text.count(question["evidence"]) == 1
