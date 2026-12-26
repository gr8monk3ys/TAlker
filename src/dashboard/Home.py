"""
TAlker: answers course questions from the course material.
Main application entry point.
"""

import os
from pathlib import Path

import streamlit as st
import streamlit_authenticator as stauth
import yaml

from src.dashboard.llm import COURSE_FILE_TYPES, NOT_COURSE_MATERIAL
from src.dashboard.providers import validate_api_keys
from src.dashboard.ui import CONFIG_PATH, login_is_off
from src.paths import DATA_DIR

st.set_page_config(page_title="TAlker", page_icon="🎓", layout="centered")


def show_home() -> None:
    st.title("🎓 TAlker")
    st.write("Answers course questions from your own course material, with sources.")

    files = [
        f
        for f in DATA_DIR.rglob("*")
        if f.suffix.lower() in COURSE_FILE_TYPES and f.name not in NOT_COURSE_MATERIAL
    ]
    providers = [name for name, ready in validate_api_keys().items() if ready]
    st.text(
        f"Course files: {len(files)}\n"
        f"Providers ready: {', '.join(providers) or 'none, add an API key to .env'}\n"
        f"Piazza login: {'set' if os.getenv('PIAZZA_EMAIL') else 'not set'}"
    )

    st.markdown("""
- **Upload** adds course files: PDF, text, Markdown or CSV.
- **Test** is the chat. Each answer shows its sources, tokens and cost.
- **Analysis** charts posts exported from Piazza.
- **Evaluation** has a second model score the answers.
- **Settings** picks the provider, the models and the search options.
- **Piazza Replies** is where drafted replies wait for your approval.
""")


@st.cache_data
def load_config(path: Path, changed_at: float) -> dict:
    """config.yaml with its passwords hashed; ``changed_at`` renews the cache.

    The login library hashes plain passwords by itself, but only on the first
    run of a session, so with a config read again on every run no login works.
    """
    config: dict = yaml.safe_load(path.read_text(encoding="utf-8"))
    users = config["credentials"]["usernames"]
    # It also compares names in lower case.
    config["credentials"]["usernames"] = {k.lower(): v for k, v in users.items()}
    stauth.Hasher.hash_passwords(config["credentials"])
    return config


def sign_in() -> None:
    config = load_config(CONFIG_PATH, CONFIG_PATH.stat().st_mtime)

    authenticator = stauth.Authenticate(
        config["credentials"],
        config["cookie"]["name"],
        config["cookie"]["key"],
        config["cookie"]["expiry_days"],
        auto_hash=False,
    )
    authenticator.login(location="sidebar")

    if st.session_state["authentication_status"]:
        with st.sidebar:
            st.write(f"Signed in as {st.session_state['name']}")
            authenticator.logout("Log out")
        show_home()
    else:
        st.title("🎓 TAlker")
        if st.session_state["authentication_status"] is False:
            st.error("Username or password is incorrect.")
        else:
            st.write("Sign in from the sidebar to ask questions about your course.")


if login_is_off():
    st.info("No config.yaml found. Running without a login.")
    show_home()
elif not CONFIG_PATH.exists():
    st.error("config.yaml is missing, so nobody can sign in.")
    st.write(
        "Copy config.example.yaml to config.yaml and change the password and the "
        "cookie key. To run without a login on your own machine, set "
        "TALKER_ALLOW_NO_AUTH=true."
    )
else:
    try:
        sign_in()
    except (yaml.YAMLError, KeyError, TypeError) as e:
        st.error(f"config.yaml is not valid: {e}")
