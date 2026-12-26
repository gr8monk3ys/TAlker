"""Does query expansion help? Does reranking?

Searches eval/course with the questions in eval/questions.json, with each step
on and off, and prints hit rate and mean reciprocal rank (MRR). A question is
a hit at k when one of the first k chunks contains its evidence sentence.

The embedding model and the reranker run locally (downloaded on first use).
Expansion needs a language model, so its output is saved in
eval/expansions.json and the measurement can be repeated without one:

    python -m eval.retrieval                        measure
    python -m eval.retrieval --write-expansions     ask LLM_MODEL again first
    python -m eval.retrieval --answers 12           also answer some questions
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

from langchain_core.documents import Document

from src.dashboard.llm import LlmChain, RAGConfig

HERE = Path(__file__).parent
EXPANSIONS = HERE / "expansions.json"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
KS = (1, 3, 5)


class SavedExpansions(LlmChain):
    """The app's own retrieval, with the expansion step read from a file."""

    saved: dict[str, list[str]] = {}

    def _expand_query(self, query: str) -> list[str]:
        if not self.config.use_query_expansion:
            return [query]
        return [query, *self.saved[query]]


def rank_of(evidence: str, documents: list[Document]) -> int | None:
    """Position of the first chunk with the evidence, from 1."""
    for rank, document in enumerate(documents, start=1):
        if evidence in document.page_content:
            return rank
    return None


def summarize(ranks: list[int | None]) -> dict[str, float]:
    scores = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) for k in KS}
    return {
        **{name: hits / len(ranks) for name, hits in scores.items()},
        "MRR": sum(1 / r for r in ranks if r) / len(ranks),
    }


def measure(chain: LlmChain, questions: list[dict]) -> dict[str, dict]:
    results = {}
    for expansion, reranker in ((0, 0), (1, 0), (0, 1), (1, 1)):
        chain.config.use_query_expansion = bool(expansion)
        chain.config.use_reranker = bool(reranker)
        if reranker and chain.reranker is None:
            raise RuntimeError("The reranker could not be loaded")

        ranks: dict[str, int | None] = {}
        silent = 0
        seconds = 0.0
        for item in questions:
            start = time.perf_counter()
            documents = chain.retrieve(item["question"])
            seconds += time.perf_counter() - start
            if item["evidence"]:
                ranks[item["question"]] = rank_of(item["evidence"], documents)
            else:
                silent += not documents
        name = {0: "neither", 1: "expansion", 2: "reranking", 3: "both"}[
            expansion + 2 * reranker
        ]
        results[name] = {
            "ranks": ranks,
            "unanswerable_with_no_result": silent,
            "ms_per_question": 1000 * seconds / len(questions),
        }
    return results


def report(results: dict[str, dict], questions: list[dict]) -> str:
    styles = {q["question"]: q["style"] for q in questions if q["evidence"]}
    unanswerable = len(questions) - len(styles)
    lines = [
        "| steps | questions | hit@1 | hit@3 | hit@5 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for group in ("all", "direct", "paraphrase"):
        for name, result in results.items():
            ranks = [
                rank
                for question, rank in result["ranks"].items()
                if group in ("all", styles[question])
            ]
            scores = summarize(ranks)
            lines.append(
                f"| {name} | {group} ({len(ranks)}) | "
                + " | ".join(f"{scores[f'hit@{k}']:.2f}" for k in KS)
                + f" | {scores['MRR']:.3f} |"
            )

    lines += ["", "Compared with neither step, per question:", ""]
    base = results["neither"]["ranks"]
    for name in ("expansion", "reranking", "both"):
        better = worse = 0
        for question, rank in results[name]["ranks"].items():
            old, new = base[question] or 99, rank or 99
            better += new < old
            worse += new > old
        lines.append(f"- {name}: {better} ranked higher, {worse} ranked lower")

    lines += ["", "Other counts:", ""]
    for name, result in results.items():
        lost = sum(rank is None for rank in result["ranks"].values())
        lines.append(
            f"- {name}: {result['unanswerable_with_no_result']} of {unanswerable} "
            f"unanswerable questions returned nothing; {lost} answerable ones "
            f"missed; {result['ms_per_question']:.0f} ms per question"
            + (" without the model call" if name in ("expansion", "both") else "")
        )
    return "\n".join(lines)


def write_expansions(chain: LlmChain, questions: list[dict]) -> None:
    chain.config.use_query_expansion = True
    saved = {}
    for item in questions:
        saved[item["question"]] = LlmChain._expand_query(chain, item["question"])[1:]
        if not saved[item["question"]]:
            raise RuntimeError(f"No expansion for: {item['question']}")
    body = {"model": chain.config.llm_model, "expansions": saved}
    EXPANSIONS.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n")


def show_answers(chain: LlmChain, questions: list[dict], count: int) -> None:
    """Every fifth answerable question, then as many unanswerable as fit."""
    answerable = [q for q in questions if q["evidence"]][::5]
    other = [q for q in questions if not q["evidence"]]
    for item in [*answerable[: count - count // 3], *other[: count // 3]]:
        start = time.perf_counter()
        response = chain.answer_once(item["question"])
        print(
            f"\nQ ({item['style']}): {item['question']}\n"
            f"A: {response.answer}\n"
            f"expected in: {item['file']}; "
            f"sources: {[s.source for s in response.sources]}; "
            f"{response.tokens_used} tokens; {time.perf_counter() - start:.0f} s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--write-expansions", action="store_true")
    parser.add_argument("--answers", type=int, default=0, metavar="N")
    args = parser.parse_args()

    questions = json.loads((HERE / "questions.json").read_text())
    config = RAGConfig.from_env()
    config.provider_config.embedding_model = EMBEDDING_MODEL
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder)
        for file in (HERE / "course").glob("*.md"):
            (data / file.name).write_text(file.read_text())
        chain = SavedExpansions(config, data_dir=data)
        if chain.setup_error:
            raise RuntimeError(chain.setup_error)
        for item in questions:
            if item["evidence"] and not rank_of(item["evidence"], chain.documents):
                raise RuntimeError(f"Split between chunks: {item['evidence']}")

        if args.write_expansions:
            write_expansions(chain, questions)
        saved = json.loads(EXPANSIONS.read_text())
        chain.saved = saved["expansions"]
        results = measure(chain, questions)
        print(
            f"\n{len(chain.documents)} chunks of up to {config.chunk_size} characters; "
            f"embeddings {EMBEDDING_MODEL}; reranker {config.reranker_model}; "
            f"expansions by {saved['model']}\n"
        )
        print(report(results, questions))

        if args.answers:
            defaults = RAGConfig()
            chain.config.use_query_expansion = defaults.use_query_expansion
            chain.config.use_reranker = defaults.use_reranker
            show_answers(chain, questions, args.answers)


if __name__ == "__main__":
    main()
