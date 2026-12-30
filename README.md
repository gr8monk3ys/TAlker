# TAlker

A teaching assistant for one course. It answers questions from the course's own
documents and lists where each answer came from, and it drafts replies to
Piazza questions for a person to approve. It is a Streamlit app built on
LangChain and ChromaDB, started for one university class.

Two popular tricks for better search were measured here before either was
trusted. On 58 questions about a small test course, reranking put the right
passage first in 81%, up from 74%. Query expansion added nothing on top of it
and costs a model call each time, so it is off. [The numbers](#do-expansion-and-reranking-help) are below.

This version has never been connected to real Piazza or to a paid model provider;
[what has been tested](#what-has-been-tested) says what that leaves. You run it
yourself: there is no hosted copy.

## What it does

**Answers from the course material.** For each question the app:

1. rewrites a follow-up ("and in which room?") into a question that stands alone,
2. optionally asks the model for other phrasings of it (query expansion),
3. searches the documents by keyword (BM25) and by meaning (embeddings) and
   merges the two rankings,
4. reranks the results with a cross-encoder,
5. has the model answer from the best five chunks, or say that the answer is not
   in the material. In that case no sources are listed.

**Drafts Piazza replies.** The bot reads open questions, writes a draft with its
sources and puts it in a queue. On the Piazza Replies page a person edits,
approves or rejects it. Only approved text is posted, and only after
`PIAZZA_POST_ENABLED=true` is set; until then posting is a dry run. If the
connection drops while posting, the draft is marked as unsure and is not sent
again until somebody has looked.

**Counts tokens and cost.** Every chat model call is recorded with the token counts
the provider returned, priced from a list in `src/dashboard/providers.py`. The
chat shows both for each answer and for the session. A price or count that is not
known is shown as unknown. Embedding calls are not counted.

**Works with several providers.**

| | chat | embeddings |
|---|---|---|
| OpenAI | yes | yes |
| Anthropic | yes | |
| Google | yes | |
| Cohere | yes | yes |
| Ollama (local) | yes | yes |
| HuggingFace (local) | | yes |

Pick them on the Settings page or in `.env`. A model that is not listed can be
typed in by name; its cost is then unknown.

There are also pages to upload documents, to chart exported Piazza posts, and to
have a second model score the answers (that one needs an OpenAI key).

## Install and run

You need Python 3.10, 3.11 or 3.12 and [Poetry](https://python-poetry.org/).

```bash
git clone https://github.com/gr8monk3ys/TAlker.git
cd TAlker
make setup
cp .env.example .env                 # add the key of your provider
cp config.example.yaml config.yaml   # change the password and the cookie key
make run
```

Open http://localhost:8501 and sign in with the name and password from
`config.yaml`. `data/sample/` has two short made-up notes, so there is something
to ask about; add your own files on the Upload page. Everything else under
`data/` is ignored by git.

The defaults use OpenAI. To run without a key, install
[Ollama](https://ollama.com), run `ollama pull llama3.1:8b` and
`ollama pull nomic-embed-text`, and put this in `.env`:

```bash
LLM_MODEL=llama3.1:8b
EMBEDDING_MODEL=nomic-embed-text
```

The reranker is a small model that is downloaded from Hugging Face on first use.
Without it the app still works and says that reranking is not available.

### Piazza

Set `PIAZZA_EMAIL`, `PIAZZA_PASSWORD` and `PIAZZA_COURSE_ID` in `.env`, then use
the Piazza Replies page or the command line:

```bash
poetry run python -m src.piazza_bot draft    # draft replies into the queue
poetry run python -m src.piazza_bot post     # post approved ones (dry run by default)
poetry run python -m src.piazza_bot export   # save open questions for the Analysis page
```

Piazza has no official API. `piazza-api` is an unofficial client, so check that
your school and Piazza's terms allow a bot before you use one. The question text
is sent to the model provider you chose; the student's name is not.

## Do expansion and reranking help?

Measured on a self-written database course (`eval/course`, 39 chunks) with 58
questions, 35 of them worded unlike the text. A question is a hit at k if one of
the first k chunks holds the sentence that answers it.

| | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| neither | 0.74 | 0.90 | 0.93 | 0.824 |
| expansion | 0.74 | 0.91 | 0.95 | 0.830 |
| reranking | 0.81 | 0.93 | 0.97 | 0.874 |
| both | 0.81 | 0.93 | 0.97 | 0.874 |

- **Reranking is on by default.** It moved the right chunk up for 10 questions
  and down for 5, and takes about a second per question on a CPU. Dropping chunks
  with a low reranker score is off, because a cutoff that removed all unrelated
  questions also lost the right chunk for 15 of the 58.
- **Expansion is off by default.** It moved 5 questions up and 2 down, added
  nothing on top of reranking, and costs one more model call per question.

The course is small and its questions were written by the same author, so treat
this as a check on the defaults, not as a benchmark. The search used
`BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2`; the
expansions were written by `llama3.1:8b`. Other embedding models, the default one
included, were not measured.

## What has been tested

- The tests run the real client library of every provider against a local stub
  server, and the real `piazza_api` client against a local stand-in for Piazza.
- No paid provider's API has been called with this version, and it has not been
  connected to real Piazza. Model names and prices come from the providers'
  documentation.
- The question answering has been run end to end with one real, small local model
  (`llama3.1:8b` in Ollama) on the test course, with the default settings. It
  answered all 58 questions; reading the answers, 5 were wrong or missed the
  point. It declined all 8 of the 12 questions without an answer that it reached
  before the job's time limit, and all 12 in an earlier run without reranking.

## Development

```bash
make test             # tests; no key or network needed
make check            # black, ruff and mypy
make eval-retrieval   # repeat the measurement above
make help             # everything else
```

```text
src/dashboard/      the app: Home.py, pages/, llm.py (pipeline), providers.py, evaluation.py
src/piazza_bot/     reading Piazza, the reply queue, posting
eval/               the retrieval measurement and its test course
tests/              tests, with stub servers for the model providers and Piazza
data/sample/        made-up demo notes
```

## Credits

By [Lorenzo Scaturchio](https://github.com/gr8monk3ys) and
[Chen Qingyu](https://github.com/JaadeChen), who worked on the first version of the
question answering chain.

## License

GPL-3.0. See [LICENSE](LICENSE).
