"""Does query expansion help? Does reranking?

Searches eval/course with the questions in eval/questions.json, with each step
on and off, and prints hit rate and mean reciprocal rank (MRR). A question is
a hit at k when one of the first k chunks contains its evidence sentence.

The embedding model and the reranker run locally (downloaded on first use).
Expansion needs a language model, so its output is saved in
eval/expansions.json and the measurement can be repeated without one:

    python -m eval.retrieval                        measure
    python -m eval.retrieval --write-expansions     ask LLM_MODEL again first
    python -m eval.retrieval --answers              also have LLM_MODEL answer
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
CUTOFFS = (0.0001, 0.001, 0.01, 0.1)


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
    for name, expansion, reranker in (
        ("neither", False, False),
        ("expansion", True, False),
        ("reranking", False, True),
        ("both", True, True),
    ):
        chain.config.use_query_expansion = expansion
        chain.config.use_reranker = reranker
        if reranker and chain.reranker is None:
            raise RuntimeError("The reranker could not be loaded")

        ranks: dict[str, int | None] = {}
        # Score of the evidence chunk, or of the best chunk if there is none.
        scores: dict[str, float | None] = {}
        start = time.perf_counter()
        for item in questions:
            question = item["question"]
            documents = chain.retrieve(question)
            rank = 1 if documents else None
            if item["evidence"]:
                rank = ranks[question] = rank_of(item["evidence"], documents)
            scores[question] = (
                documents[rank - 1].metadata.get("relevance_score") if rank else None
            )
        results[name] = {
            "ranks": ranks,
            "scores": scores,
            "ms": 1000 * (time.perf_counter() - start) / len(questions),
        }
    return results


def report(results: dict[str, dict], questions: list[dict]) -> str:
    styles = {q["question"]: q["style"] for q in questions if q["evidence"]}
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

    lines += ["", "Time per question, without the expansion's model call:", ""]
    lines += [f"- {name}: {result['ms']:.0f} ms" for name, result in results.items()]

    scores = results["reranking"]["scores"]
    none = [scores[q["question"]] or 0 for q in questions if not q["evidence"]]
    lines += [
        "",
        "If chunks below a reranker score were dropped:",
        "",
        "| score | answerable questions losing their chunk | unanswerable left empty |",
        "|---|---|---|",
    ]
    for cutoff in CUTOFFS:
        lost = sum(s is not None and s < cutoff for q, s in scores.items() if q in base)
        empty = sum(score < cutoff for score in none)
        lines.append(f"| {cutoff} | {lost} of {len(base)} | {empty} of {len(none)} |")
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


def answer_all(chain: LlmChain, questions: list[dict]) -> str:
    """Print every answer, and count the refusals."""
    counts = {"answered": 0, "refused with the evidence": 0, "refused without it": 0}
    refused_other = other = 0
    for item in questions:
        documents: list[Document] = chain.retrieve(item["question"])
        response = chain.answer_once(item["question"])
        print(f"\nQ ({item['style']}): {item['question']}\nA: {response.answer}")
        if not item["evidence"]:
            other += 1
            refused_other += not response.found
        elif response.found:
            counts["answered"] += 1
        elif rank_of(item["evidence"], documents):
            counts["refused with the evidence"] += 1
        else:
            counts["refused without it"] += 1
    usage = chain.token_tracker.get_summary()
    return (
        f"Answerable: {counts}. Unanswerable: {refused_other} of {other} refused. "
        f"{usage['total_calls']} calls, {usage['total_tokens']} tokens, "
        f"{usage['calls_without_tokens']} calls without a token count."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--write-expansions", action="store_true")
    parser.add_argument("--answers", action="store_true")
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
            summaries = []
            chain.config.use_query_expansion = False
            for reranker in (False, True):
                chain.config.use_reranker = reranker
                chain.token_tracker.reset()
                print(f"\n===== Answers, reranking {'on' if reranker else 'off'}")
                summary = answer_all(chain, questions)
                summaries.append(f"reranking {'on' if reranker else 'off'}: {summary}")
            print("\n" + "\n".join([f"Answers by {config.llm_model}", *summaries]))


if __name__ == "__main__":
    main()
