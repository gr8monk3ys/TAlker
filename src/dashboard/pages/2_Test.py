"""
Chat with the course material: answers, their sources, and what they cost.
"""

import streamlit as st

from src.dashboard.ui import format_cost, get_chain, require_login, show_usage

EXAMPLE_QUESTIONS = [
    "What are the grading policies?",
    "When are the assignments due?",
    "When are office hours?",
]

st.set_page_config(page_title="Test Bot", page_icon="🧪", layout="centered")

require_login()
chain = get_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_answer(message: dict) -> None:
    st.markdown(message["content"])
    # Not markdown: the text comes from uploaded files.
    for source in message["sources"]:
        name = source.source + (f", page {source.page}" if source.page else "")
        score = (
            "keyword match"
            if source.relevance_score is None
            else f"relevance {source.relevance_score:.2f}"
        )
        with st.expander(f"📄 {name} ({score})"):
            st.text(source.content)
    if message["tokens"] == 0:
        st.caption("No model call was needed.")
    else:
        tokens = "unknown" if message["tokens"] is None else f"{message['tokens']:,}"
        # The dollar sign would start a formula.
        cost = format_cost(message["cost"]).replace("$", "\\$")
        st.caption(f"{message['model']} · {tokens} tokens · cost {cost}")


st.title("🧪 Test Bot")
st.write("Ask about the uploaded course material. Every answer lists its sources.")

if chain.index_is_stale() and not chain.setup_error:
    st.info("Files changed since the index was built. Press Rebuild Index to use them.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            show_answer(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("Ask about your course...")
if not st.session_state.messages:
    for example in EXAMPLE_QUESTIONS:
        if st.button(example):
            question = example

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching the course material..."):
        response = chain.get_structured_response(question)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "sources": response.sources,
            "tokens": response.tokens_used,
            "cost": response.cost,
            "model": response.model_used,
        }
    )
    st.rerun()

with st.sidebar:
    config = chain.config
    st.markdown("### Setup")
    if config.use_reranker:
        reranking = "on" if chain.reranker else "on, but the model could not be loaded"
    else:
        reranking = "off"
    st.text(
        f"Model: {config.llm_model}\n"
        f"Embeddings: {config.embedding_model}\n"
        f"Query expansion: {'on' if config.use_query_expansion else 'off'}\n"
        f"Reranking: {reranking}\n"
        f"Chunks in the index: {len(chain.documents)}"
    )

    if st.button("Rebuild Index"):
        with st.spinner("Rebuilding the index..."):
            rebuilt = chain.rebuild_index()
        if rebuilt:
            st.success("Index rebuilt.")
        else:
            st.error(chain.setup_error or "There are no documents to index.")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        chain.clear_history()
        st.rerun()

    st.markdown("### Usage")
    show_usage(chain.token_tracker)
