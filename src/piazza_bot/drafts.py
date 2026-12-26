"""The reply queue: drafts wait here until a person approves them.

A draft moves one way:

    pending -> approved -> posting -> posted
            -> rejected           -> unsure

``posting`` is written before Piazza is called. If the call fails or the
process dies half-way, nobody can know whether the reply went out, so the
draft is never sent again by itself: a person looks at Piazza and says which.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.paths import DATA_DIR

QUEUE_PATH = DATA_DIR / "piazza_drafts.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY,
    course_id TEXT NOT NULL,
    post_id INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('answer', 'followup')),
    question TEXT NOT NULL,
    draft TEXT NOT NULL,
    reply TEXT NOT NULL,
    sources TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'approved', 'rejected', 'posting', 'posted', 'unsure')
    ),
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (course_id, post_id)
)
"""


@dataclass
class Draft:
    id: int
    course_id: str
    post_id: int
    kind: str  # "answer" or "followup"
    question: str
    draft: str  # What the bot wrote; empty when the material has no answer
    reply: str  # What gets posted, after the person's edits
    sources: list[str]
    status: str
    note: str
    created_at: str
    updated_at: str


class DraftQueue:
    """Drafts in a SQLite file, one per Piazza post."""

    def __init__(self, path: Path | None = None):
        self.path = path or QUEUE_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(
        self,
        course_id: str,
        post_id: int,
        question: str,
        draft: str,
        sources: list[str],
        kind: str = "answer",
    ) -> bool:
        """Queue a draft. False if this post already has one."""
        with self._connect() as db:
            added = db.execute(
                "INSERT OR IGNORE INTO drafts (course_id, post_id, kind, question,"
                " draft, reply, sources, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    course_id,
                    post_id,
                    kind,
                    question,
                    draft,
                    draft,
                    json.dumps(sources),
                    _now(),
                    _now(),
                ),
            )
            return added.rowcount == 1

    def has(self, course_id: str, post_id: int) -> bool:
        with self._connect() as db:
            row = db.execute(
                "SELECT 1 FROM drafts WHERE course_id = ? AND post_id = ?",
                (course_id, post_id),
            ).fetchone()
            return row is not None

    def list(self, *statuses: str) -> list[Draft]:
        """Drafts with any of these statuses, oldest first."""
        marks = ",".join("?" * len(statuses))
        with self._connect() as db:
            rows = db.execute(
                f"SELECT * FROM drafts WHERE status IN ({marks}) ORDER BY id",
                statuses,
            ).fetchall()
        return [Draft(**{**dict(r), "sources": json.loads(r["sources"])}) for r in rows]

    def approve(self, draft_id: int, reply: str) -> bool:
        """Approve this exact text for posting."""
        if not reply.strip():
            raise ValueError("An approved reply needs some text")
        return self._move(draft_id, ("pending",), "approved", reply=reply)

    def reject(self, draft_id: int, note: str = "") -> bool:
        return self._move(draft_id, ("pending", "approved"), "rejected", note=note)

    def claim(self, draft_id: int) -> bool:
        """Take an approved draft for posting. Only one caller ever gets True."""
        return self._move(draft_id, ("approved",), "posting")

    def mark_posted(self, draft_id: int) -> bool:
        return self._move(draft_id, ("posting", "unsure"), "posted", note="")

    def mark_unsure(self, draft_id: int, note: str) -> bool:
        return self._move(draft_id, ("posting",), "unsure", note=note)

    def allow_retry(self, draft_id: int) -> bool:
        """A person checked Piazza and the reply is not there."""
        return self._move(draft_id, ("posting", "unsure"), "approved", note="")

    def _move(
        self, draft_id: int, old: tuple[str, ...], new: str, **changes: str
    ) -> bool:
        """Change status only from the expected one, in a single statement."""
        changes = {**changes, "status": new, "updated_at": _now()}
        assignments = ", ".join(f"{column} = ?" for column in changes)
        marks = ",".join("?" * len(old))
        with self._connect() as db:
            moved = db.execute(
                f"UPDATE drafts SET {assignments} WHERE id = ? AND status IN ({marks})",
                (*changes.values(), draft_id, *old),
            )
            return moved.rowcount == 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
