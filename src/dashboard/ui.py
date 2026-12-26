"""Things the pages share: the login check, the chain, and the usage table."""

import os
from pathlib import Path
from typing import Any

import streamlit as st

from src.dashboard.llm import LlmChain
from src.dashboard.providers import TokenTracker

CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.yaml"


def login_is_off() -> bool:
    """Only without a config.yaml, and only when asked for explicitly."""
    return (
        not CONFIG_PATH.exists()
        and os.getenv("TALKER_ALLOW_NO_AUTH", "false").lower() == "true"
    )


def require_login() -> None:
    """Stop the page unless the user signed in on the Home page.

    Streamlit serves every page at its own address, so each one has to check.
    """
    if not login_is_off() and not st.session_state.get("authentication_status"):
        st.warning("Please sign in on the Home page first.")
        st.stop()


def get_chain() -> LlmChain:
    """This session's chain, built on first use."""
    if "llm_chain" not in st.session_state:
        with st.spinner("Opening the course index..."):
            st.session_state.llm_chain = LlmChain()
    chain: LlmChain = st.session_state.llm_chain
    return chain


def format_cost(cost: float | None) -> str:
    if cost is None:
        return "unknown"
    if cost == 0:
        return "$0"
    return f"${cost:.6f}" if cost < 0.01 else f"${cost:.2f}"


def _total(amount: str, without: int) -> str:
    return amount if not without else f"{amount} + {without} call(s) unknown"


def show_usage(tracker: TokenTracker) -> None:
    """Token and cost totals for this session, per model."""
    usage: dict[str, Any] = tracker.get_summary()
    if not usage["total_calls"]:
        st.caption("No model calls yet.")
        return

    for name, model in usage["by_model"].items():
        tokens = f"{model['input_tokens']:,} in, {model['output_tokens']:,} out"
        # All calls unpriced: there is no known part to show.
        cost = (
            "unknown"
            if model["calls_without_cost"] == model["calls"]
            else _total(format_cost(model["total_cost"]), model["calls_without_cost"])
        )
        st.markdown(f"**{name}**")
        st.text(
            f"Calls: {model['calls']}\n"
            f"Tokens: {_total(tokens, model['calls_without_tokens'])}\n"
            f"Cost: {cost}"
        )
    st.caption(
        "Token counts are the provider's own, at list price, for chat calls in "
        "this session. Embedding calls are not counted."
    )
