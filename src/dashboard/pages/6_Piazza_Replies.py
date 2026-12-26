"""
Read, edit and approve the replies the bot drafted for Piazza.
"""

import streamlit as st

from src.dashboard.ui import get_chain, require_login
from src.piazza_bot.bot import posting_enabled, rag_handler
from src.piazza_bot.drafts import DraftQueue
from src.piazza_bot.profile import Profile

st.set_page_config(page_title="Piazza Replies", page_icon="💬", layout="centered")

require_login()
queue = DraftQueue()

st.title("💬 Piazza Replies")
st.write("The bot drafts. Nothing is posted until you approve it here.")
if posting_enabled():
    st.warning("Posting is on. Approved replies go to Piazza when you press Post.")
else:
    st.info("Dry run: posting is off. Set PIAZZA_POST_ENABLED=true in .env to post.")

if st.button("Check Piazza for new questions"):
    try:
        with st.spinner("Reading Piazza and drafting replies..."):
            bot = Profile().bot(queue)
            bot.register_post_handler(rag_handler(get_chain()))
            count = bot.draft_replies()
        st.success(f"{count} new draft(s).")
    except Exception as e:
        st.error(f"Could not draft replies: {e}")

pending = queue.list("pending")
st.subheader(f"To review ({len(pending)})")
for draft in pending:
    with st.container(border=True):
        st.markdown(f"**Question @{draft.post_id}**")
        st.text(draft.question)
        if not draft.draft:
            st.caption("The course material has no answer. Write one, or reject.")
        reply = st.text_area(
            "Reply", value=draft.reply, key=f"reply_{draft.id}", height=160
        )
        approve, reject = st.columns(2)
        if approve.button(
            "Approve", key=f"approve_{draft.id}", type="primary", width="stretch"
        ):
            if reply.strip():
                queue.approve(draft.id, reply)
                st.rerun()
            st.error("Write a reply before approving it.")
        if reject.button("Reject", key=f"reject_{draft.id}", width="stretch"):
            queue.reject(draft.id)
            st.rerun()

approved = queue.list("approved")
st.subheader(f"Approved, not posted ({len(approved)})")
for draft in approved:
    with st.container(border=True):
        st.markdown(f"**Question @{draft.post_id}**")
        st.text(draft.reply)
        if st.button("Reject", key=f"withdraw_{draft.id}"):
            queue.reject(draft.id)
            st.rerun()
if approved and st.button("Post approved replies", disabled=not posting_enabled()):
    try:
        with st.spinner("Posting..."):
            results = Profile().bot(queue).post_approved()
        st.session_state.post_results = [
            f"@{r.draft.post_id}: {r.outcome}" for r in results
        ]
        st.rerun()
    except Exception as e:
        st.error(f"Could not reach Piazza: {e}")
for line in st.session_state.pop("post_results", []):
    st.write(line)

# "posting" is also here: the process may have stopped half-way.
unsure = queue.list("posting", "unsure")
if unsure:
    st.subheader(f"May or may not have been posted ({len(unsure)})")
    st.write("Look at the question on Piazza, then say what you found.")
    for draft in unsure:
        with st.container(border=True):
            st.markdown(f"**Question @{draft.post_id}**")
            st.text(draft.reply)
            st.caption(draft.note or "Posting did not finish.")
            if st.button("It is there", key=f"there_{draft.id}"):
                queue.mark_posted(draft.id)
                st.rerun()
            if st.button("It is not there, try again", key=f"retry_{draft.id}"):
                queue.allow_retry(draft.id)
                st.rerun()

posted = queue.list("posted")
if posted:
    st.subheader(f"Posted ({len(posted)})")
    for draft in posted:
        with st.expander(f"Question @{draft.post_id}"):
            st.text(draft.reply)
