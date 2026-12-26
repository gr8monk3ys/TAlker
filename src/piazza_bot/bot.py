"""Reads questions from Piazza, drafts replies, and posts the approved ones.

Nothing here posts text that a person has not approved: drafting only writes
to the queue, and post_approved() is the only method that writes to Piazza.
"""

import html
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd
import piazza_api
import requests

from src.paths import DATA_DIR

from .drafts import Draft, DraftQueue
from .responses import Answer, Followup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

Post = dict[str, Any]
Handler = Callable[[Post], Answer | Followup | str | None]


def posting_enabled() -> bool:
    """Posting to Piazza is off unless it is switched on explicitly."""
    return os.getenv("PIAZZA_POST_ENABLED", "").lower() == "true"


def rag_handler(llm_chain: Any) -> Handler:
    """Drafts answers from the course material.

    Raises if the model call fails, so an error message is never queued as if
    it were a reply.
    """

    def draft_answer(post_info: Post) -> Answer:
        response = llm_chain.answer_once(post_info["question"])
        if not response.found:
            return Answer("")
        names = [
            source.source + (f", page {source.page}" if source.page else "")
            for source in response.sources
        ]
        names = list(dict.fromkeys(names))
        return Answer(f"{response.answer}\n\nSources: {'; '.join(names)}", names)

    return draft_answer


@dataclass
class PostResult:
    draft: Draft
    # "dry run", "posted", "already answered", "unsure", "not reached"
    # or "other course"
    outcome: str


class PiazzaBot:
    POST_LOOKBACK_LIMIT = 10

    def __init__(
        self,
        network: Any,
        user_profile: dict[str, Any],
        course_id: str,
        queue: DraftQueue,
    ):
        self.network = network
        self.user_profile = user_profile
        self.course_id = course_id
        self.queue = queue
        self.post_handlers: list[Handler] = []
        self.df = pd.DataFrame(
            columns=["username", "content", "post_id", "status", "timestamp"]
        )

    def get_posts(self, time_limit: float = 3600) -> list[Post]:
        """
        Fetch the latest posts, retrying for up to ``time_limit`` seconds.

        Piazza always returns the same newest posts, so fetching stops as soon
        as a batch brings nothing new.
        """
        all_posts: dict[Any, Post] = {}
        start_time = time.time()
        backoff_time = 4

        while True:
            if time.time() - start_time > time_limit:
                logger.info("Reached time limit for fetching posts.")
                break

            try:
                batch = list(
                    self.network.iter_all_posts(limit=self.POST_LOOKBACK_LIMIT)
                )
            except (
                piazza_api.exceptions.RequestError,
                piazza_api.exceptions.AuthenticationError,
                requests.exceptions.ConnectionError,
                ConnectionError,
            ) as e:
                logger.error(
                    "RequestError: %s. Retrying in %s seconds.", e, backoff_time
                )
                time.sleep(backoff_time)
                backoff_time *= 2
                if backoff_time > time_limit:
                    logger.info("Backoff time exceeded time limit. Ending fetch.")
                    break
                continue

            new = {post["nr"]: post for post in batch if post["nr"] not in all_posts}
            if not new:
                logger.info("No more posts to fetch.")
                break
            all_posts.update(new)
            backoff_time = 4  # Reset backoff time after success
            time.sleep(2)

        return list(all_posts.values())

    def get_user_info(self, post: Post) -> Post | None:
        """Extract user information from a post."""
        history = post["history"][0]
        # Anonymous posts carry "uid_a", signed ones "uid".
        user_id = history.get("uid_a") or history.get("uid")

        if user_id is None:
            logger.error("No user id in post history for post_id: %s", post.get("nr"))
            return None

        user_info = self.network.get_users([user_id])
        if not user_info:
            logger.error("No user information found for user_id: %s", user_id)

        return {
            "username": user_info[0]["name"] if user_info else "Anonymous",
            "content": history["content"],
            "post_id": post["nr"],
            "status": post["status"],
            "timestamp": post.get("created"),
        }

    def already_answered(self, post: Post) -> bool:
        """Whether an instructor answered, or this account replied in any way."""
        for child in post.get("children") or []:
            authors = {child.get("uid")} | {
                version.get("uid") for version in child.get("history") or []
            }
            if child.get("type") == "i_answer" or (
                self.user_profile["user_id"] in authors
            ):
                logger.info("Skipping post @%s - already answered.", post["nr"])
                return True
        return False

    def should_skip_post(self, post: Post) -> bool:
        """Determines if a post should be ignored based on its content or status."""
        if (
            post.get("type", "question") != "question"
            or post.get("bucket_name") == "Pinned"
            or post.get("config", {}).get("is_announcement", 0) == 1
        ):
            return True
        return self.already_answered(post)

    def export_posts(self) -> None:
        """Write the open questions to posts.csv for the Analysis page."""
        posts_data = []
        for post in self.get_posts():
            if self.should_skip_post(post):
                continue
            post_info = self.get_user_info(post)
            if post_info is not None:
                posts_data.append(post_info)
        self.df = pd.DataFrame(posts_data, columns=self.df.columns)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(DATA_DIR / "posts.csv")

    def register_post_handler(self, handler_func: Handler) -> Handler:
        self.post_handlers.append(handler_func)
        return handler_func

    def draft_reply(self, post: Post) -> bool:
        """Queue one draft made of what the handlers return. Posts nothing.

        An empty draft is queued too: the course material has no answer, so a
        person has to write one.
        """
        if self.queue.has(self.course_id, post["nr"]):
            return False

        history = post["history"][0]
        title, content = (
            _plain_text(history.get(part) or "") for part in ("subject", "content")
        )
        post_info = {
            "post_id": post["nr"],
            "title": title,
            "content": content,
            "question": "\n".join(part for part in (title, content) if part),
        }
        responses = [
            Followup(response) if isinstance(response, str) else response
            for handler in self.post_handlers
            if (response := handler(post_info)) is not None
        ]
        if not responses:
            return False

        return self.queue.add(
            self.course_id,
            post["nr"],
            question=post_info["question"],
            draft="\n\n---\n\n".join(r.text for r in responses if r.text),
            sources=[s for r in responses for s in r.sources],
            kind=(
                "answer"
                if any(isinstance(r, Answer) for r in responses)
                else "followup"
            ),
        )

    def draft_replies(self) -> int:
        """Draft a reply to every open question that has none. Posts nothing."""
        return sum(
            self.draft_reply(post)
            for post in self.get_posts(time_limit=300)
            if not self.should_skip_post(post)
        )

    def post_approved(self, dry_run: bool | None = None) -> list[PostResult]:
        """Post the approved drafts, each at most once.

        With ``dry_run``, or without PIAZZA_POST_ENABLED=true, it only reports
        what it would post.
        """
        dry_run = dry_run or not posting_enabled()
        return [
            PostResult(draft, outcome)
            for draft in self.queue.list("approved")
            if (outcome := self._post(draft, dry_run)) is not None
        ]

    def _post(self, draft: Draft, dry_run: bool) -> str | None:
        if draft.course_id != self.course_id:
            # Post numbers start again in every course, so this one would land
            # under a different question.
            return "other course"
        if dry_run:
            return "dry run"

        try:
            post = self.network.get_post(draft.post_id)
        except Exception as e:
            # Nothing was sent, so the draft stays approved for the next run.
            logger.error("Could not open post @%s: %s", draft.post_id, e)
            return "not reached"

        if self.already_answered(post):
            self.queue.reject(draft.id, note="Already answered on Piazza")
            return "already answered"

        if not self.queue.claim(draft.id):
            return None  # Another process has it.

        try:
            content = _reply_html(draft.reply)
            if draft.kind == "answer":
                self.network.create_instructor_answer(post, content, revision=0)
            else:
                self.network.create_followup(post, content)
        except Exception as e:
            logger.error("Posting to @%s failed: %s", draft.post_id, e)
            self.queue.mark_unsure(draft.id, str(e))
            return "unsure"

        self.queue.mark_posted(draft.id)
        return "posted"


def _plain_text(content: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", content))
    return re.sub(r"\s+", " ", text).strip()


def _reply_html(text: str) -> str:
    """Piazza treats content with <p> tags as HTML."""
    paragraphs = re.split(r"\n\s*\n", text.strip())
    return "".join(
        "<p>" + html.escape(p, quote=False).replace("\n", "<br>") + "</p>"
        for p in paragraphs
    )
