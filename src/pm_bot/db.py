import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pm_bot.domain import (
    CONTEXT_MESSAGES,
    DAY,
    DEFAULT_UPDATE_INTERVAL_MINUTES,
    Binding,
    Note,
    Operation,
    Project,
    PullBatch,
    ReviewWork,
    Room,
)

SCHEMA = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS projects (
    slug TEXT PRIMARY KEY, repository TEXT NOT NULL, branch TEXT NOT NULL,
    issues_enabled INTEGER NOT NULL DEFAULT 1 CHECK (issues_enabled IN (0, 1)),
    approval_required INTEGER NOT NULL DEFAULT 0 CHECK (approval_required IN (0, 1))
);
CREATE TABLE IF NOT EXISTS files (
    slug TEXT REFERENCES projects(slug), path TEXT NOT NULL, PRIMARY KEY (slug, path)
);
CREATE TABLE IF NOT EXISTS bindings (
    chat INTEGER PRIMARY KEY, slug TEXT NOT NULL REFERENCES projects(slug), id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inbox (
    id INTEGER PRIMARY KEY, received_at INTEGER NOT NULL, payload TEXT
);
CREATE TABLE IF NOT EXISTS polling (
    key INTEGER PRIMARY KEY CHECK (key = 1), last_id INTEGER NOT NULL, last_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    chat INTEGER NOT NULL, thread INTEGER NOT NULL, id INTEGER NOT NULL, version INTEGER NOT NULL,
    date INTEGER NOT NULL, body TEXT NOT NULL, queued_at INTEGER, author INTEGER,
    PRIMARY KEY (chat, thread, id)
);
CREATE INDEX IF NOT EXISTS messages_queue ON messages(queued_at) WHERE queued_at IS NOT NULL;
CREATE TABLE IF NOT EXISTS review_work (
    chat INTEGER NOT NULL, thread INTEGER NOT NULL, ready_at INTEGER NOT NULL,
    payload TEXT NOT NULL, PRIMARY KEY (chat, thread)
);
CREATE TABLE IF NOT EXISTS review_paused (
    chat INTEGER NOT NULL, thread INTEGER NOT NULL, id INTEGER NOT NULL, version INTEGER NOT NULL,
    PRIMARY KEY (chat, thread, id),
    FOREIGN KEY (chat, thread, id) REFERENCES messages ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS operations (
    id TEXT PRIMARY KEY, chat INTEGER NOT NULL, thread INTEGER NOT NULL,
    created_at INTEGER NOT NULL, status TEXT NOT NULL, next_at INTEGER, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS operations_due ON operations(next_at) WHERE next_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS operations_pull ON operations(json_extract(payload, '$.pull_id'))
    WHERE json_extract(payload, '$.pull_id') IS NOT NULL;
CREATE TABLE IF NOT EXISTS pulls (
    id TEXT PRIMARY KEY, project_slug TEXT NOT NULL REFERENCES projects(slug),
    branch TEXT NOT NULL, base TEXT NOT NULL, number INTEGER,
    state TEXT NOT NULL DEFAULT 'active' CHECK (state IN ('active', 'merged', 'closed')),
    next_at INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS active_pull ON pulls(project_slug) WHERE state = 'active';
CREATE INDEX IF NOT EXISTS pulls_due ON pulls(next_at) WHERE state = 'active';
CREATE TABLE IF NOT EXISTS pull_notices (
    pull_id TEXT NOT NULL REFERENCES pulls(id), binding_id TEXT NOT NULL,
    chat INTEGER NOT NULL, thread INTEGER NOT NULL, part INTEGER NOT NULL,
    filename TEXT NOT NULL, diff TEXT NOT NULL, caption TEXT NOT NULL, paths TEXT NOT NULL,
    next_at INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, summary TEXT,
    PRIMARY KEY (pull_id, binding_id, chat, thread, part)
);
CREATE INDEX IF NOT EXISTS pull_notices_due ON pull_notices(next_at);
CREATE TABLE IF NOT EXISTS issue_commit_attempts (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    operation_id TEXT NOT NULL UNIQUE REFERENCES operations(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS issue_commit_watermarks (
    project_slug TEXT PRIMARY KEY REFERENCES projects(slug),
    sequence INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS proposal_messages (
    chat INTEGER NOT NULL, thread INTEGER NOT NULL, message_id INTEGER NOT NULL,
    operation_id TEXT NOT NULL REFERENCES operations(id) ON DELETE CASCADE,
    PRIMARY KEY (chat, thread, message_id)
);
CREATE INDEX IF NOT EXISTS proposal_messages_operation ON proposal_messages(operation_id);
CREATE TABLE IF NOT EXISTS issue_jobs (
    project_slug TEXT PRIMARY KEY REFERENCES projects(slug),
    id TEXT NOT NULL UNIQUE,
    chat INTEGER NOT NULL,
    thread INTEGER NOT NULL,
    binding_id TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    next_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS issue_jobs_due ON issue_jobs(next_at);
CREATE TABLE IF NOT EXISTS issue_sync_requests (
    project_slug TEXT PRIMARY KEY REFERENCES projects(slug),
    chat INTEGER NOT NULL,
    thread INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS issue_cooldowns (
    repository TEXT PRIMARY KEY COLLATE NOCASE, ready_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS issue_job_changes (
    job_id TEXT NOT NULL REFERENCES issue_jobs(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('created', 'updated', 'closed')),
    issue_number INTEGER NOT NULL,
    PRIMARY KEY (job_id, kind, issue_number)
);
CREATE TABLE IF NOT EXISTS issue_links (
    project_slug TEXT NOT NULL REFERENCES projects(slug),
    key TEXT NOT NULL,
    issue_number INTEGER,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    comment_id INTEGER,
    comment_pending INTEGER NOT NULL DEFAULT 0 CHECK (comment_pending IN (0, 1)),
    PRIMARY KEY (project_slug, key)
);
"""


@dataclass(frozen=True)
class IssueJob:
    id: str
    project_slug: str
    room: Room
    binding_id: str
    attempts: int
    created_at: int


@dataclass(frozen=True)
class IssueLink:
    project_slug: str
    key: str
    issue_number: int | None
    title: str
    summary: str
    comment_id: int | None
    comment_pending: bool = False


@dataclass(frozen=True)
class PullNotice:
    pull_id: str
    binding_id: str
    room: Room
    part: int
    filename: str
    diff: str
    caption: str
    paths: tuple[str, ...]
    attempts: int = 0
    summary: str | None = None


class Store:
    def __init__(
        self, path: Path, *, update_interval_minutes: int = DEFAULT_UPDATE_INTERVAL_MINUTES
    ) -> None:
        self.update_interval_seconds = update_interval_minutes * 60
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(projects)")}
        if "issues_enabled" not in columns:
            self.db.execute(
                "ALTER TABLE projects ADD COLUMN issues_enabled INTEGER NOT NULL"
                " DEFAULT 1 CHECK (issues_enabled IN (0, 1))"
            )
        with self.db:
            notice_columns = {
                row["name"] for row in self.db.execute("PRAGMA table_info(pull_notices)")
            }
            if "summary" not in notice_columns:
                self.db.execute("ALTER TABLE pull_notices ADD COLUMN summary TEXT")
            if "approval_required" not in columns:
                self.db.execute(
                    "ALTER TABLE projects ADD COLUMN approval_required INTEGER NOT NULL"
                    " DEFAULT 0 CHECK (approval_required IN (0, 1))"
                )
            self.db.execute(
                """UPDATE operations SET status = 'closed', next_at = NULL,
                   payload = json_set(payload, '$.status', 'closed', '$.next_at', NULL,
                                      '$.changes', json('{}'))
                   WHERE status = 'pending' AND NOT COALESCE(
                       json_extract(payload, '$.via_pull'), 0)"""
            )

    def close(self) -> None:
        self.db.close()

    def create_project(self, slug: str, repository: str, branch: str) -> bool:
        with self.db:
            return (
                self.db.execute(
                    "INSERT OR IGNORE INTO projects (slug, repository, branch) VALUES (?, ?, ?)",
                    (slug, repository, branch),
                ).rowcount
                == 1
            )

    def project(self, slug: str) -> Project | None:
        row = self.db.execute("SELECT * FROM projects WHERE slug = ?", (slug,)).fetchone()
        if row is None:
            return None
        paths = tuple(
            row["path"]
            for row in self.db.execute(
                "SELECT path FROM files WHERE slug = ? ORDER BY path", (slug,)
            )
        )
        return Project(
            row["slug"],
            row["repository"],
            row["branch"],
            paths,
            bool(row["issues_enabled"]),
            bool(row["approval_required"]),
        )

    def set_approval_required(self, slug: str, enabled: bool) -> None:
        with self.db:
            self.db.execute(
                "UPDATE projects SET approval_required = ? WHERE slug = ?", (enabled, slug)
            )
            if not enabled:
                self.db.execute(
                    """UPDATE operations SET status = 'closed', next_at = NULL,
                       payload = json_set(payload, '$.status', 'closed', '$.next_at', NULL,
                                          '$.changes', json('{}'), '$.originals', json('{}'))
                       WHERE status = 'pending' AND json_extract(payload, '$.binding_id') IN (
                           SELECT id FROM bindings WHERE slug = ?)""",
                    (slug,),
                )

    @staticmethod
    def _pull(row: sqlite3.Row | None) -> PullBatch | None:
        if row is None:
            return None
        return PullBatch(
            row["id"],
            row["project_slug"],
            row["branch"],
            row["base"],
            row["number"],
            row["state"],
            row["attempts"],
        )

    def get_pull(self, pull_id: str) -> PullBatch | None:
        return self._pull(
            self.db.execute("SELECT * FROM pulls WHERE id = ?", (pull_id,)).fetchone()
        )

    def active_pull(self, slug: str) -> PullBatch | None:
        return self._pull(
            self.db.execute(
                "SELECT * FROM pulls WHERE project_slug = ? AND state = 'active'", (slug,)
            ).fetchone()
        )

    def start_pull(self, slug: str, base: str, now: int) -> PullBatch:
        pull_id = uuid4().hex
        with self.db:
            self.db.execute(
                "INSERT INTO pulls(id, project_slug, branch, base, next_at) VALUES (?, ?, ?, ?, ?)",
                (pull_id, slug, f"pm-bot/{slug}/{pull_id}", base, now),
            )
        pull = self.get_pull(pull_id)
        assert pull is not None
        return pull

    def due_pull(self, now: int) -> PullBatch | None:
        return self._pull(
            self.db.execute(
                """SELECT * FROM pulls WHERE state = 'active' AND next_at <= ?
               ORDER BY next_at, id LIMIT 1""",
                (now,),
            ).fetchone()
        )

    def defer_pull(
        self, pull_id: str, next_at: int, *, number: int | None = None, attempts: int = 0
    ) -> None:
        with self.db:
            self.db.execute(
                """UPDATE pulls SET number = COALESCE(?, number), next_at = ?, attempts = ?
                   WHERE id = ? AND state = 'active'""",
                (number, next_at, attempts, pull_id),
            )

    def pull_operations(self, pull_id: str) -> list[Operation]:
        return [
            Operation.model_validate_json(row["payload"])
            for row in self.db.execute(
                """SELECT payload FROM operations WHERE json_extract(payload, '$.pull_id') = ?
                   ORDER BY created_at, rowid""",
                (pull_id,),
            )
        ]

    def stage_pull_operation(self, op: Operation, pull: PullBatch, now: int) -> None:
        with self.db:
            self._save_operation(op)
            self.db.execute(
                "UPDATE pulls SET next_at = MIN(next_at, ?) WHERE id = ? AND state = 'active'",
                (now, pull.id),
            )

    def finish_pull(
        self,
        pull: PullBatch,
        number: int,
        state: Literal["merged", "closed"],
        operations: list[Operation],
        notices: list[PullNotice],
        now: int,
    ) -> None:
        with self.db:
            changed = self.db.execute(
                """UPDATE pulls SET state = ?, number = ? WHERE id = ? AND state = 'active'""",
                (state, number, pull.id),
            ).rowcount
            if not changed:
                return
            for op in operations:
                self._save_operation(op)
            self.db.executemany(
                """INSERT INTO pull_notices
                   (pull_id, binding_id, chat, thread, part,
                    filename, diff, caption, paths, next_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    (
                        n.pull_id,
                        n.binding_id,
                        n.room.chat_id,
                        n.room.thread_id,
                        n.part,
                        n.filename,
                        n.diff,
                        n.caption,
                        json.dumps(n.paths),
                        now,
                    )
                    for n in notices
                ),
            )
            if state == "merged":
                self.db.execute(
                    """INSERT INTO issue_commit_watermarks (project_slug, sequence)
                       SELECT ?, COALESCE(MAX(sequence), 0) FROM issue_commit_attempts
                       WHERE TRUE ON CONFLICT(project_slug) DO UPDATE SET
                           sequence = MAX(sequence, excluded.sequence)""",
                    (pull.project_slug,),
                )
                self.db.execute(
                    "DELETE FROM issue_jobs WHERE project_slug = ?", (pull.project_slug,)
                )
                self.db.execute(
                    """INSERT INTO issue_jobs
                       (project_slug, id, chat, thread, binding_id, created_at, next_at)
                       SELECT slug, ?, 0, 0, '', ?, ? FROM projects
                       WHERE slug = ? AND issues_enabled""",
                    (f"pull:{pull.id}", now, now, pull.project_slug),
                )

    def due_pull_notice(self, now: int) -> PullNotice | None:
        row = self.db.execute(
            """SELECT * FROM pull_notices WHERE next_at <= ?
               ORDER BY next_at, pull_id, chat, thread, part LIMIT 1""",
            (now,),
        ).fetchone()
        if row is None:
            return None
        return PullNotice(
            row["pull_id"],
            row["binding_id"],
            Room(row["chat"], row["thread"]),
            row["part"],
            row["filename"],
            row["diff"],
            row["caption"],
            tuple(json.loads(row["paths"])),
            row["attempts"],
            row["summary"],
        )

    def finish_pull_notice(
        self, notice: PullNotice, retry_at: int | None = None, *, summary: str | None = None
    ) -> None:
        key = (
            notice.pull_id,
            notice.binding_id,
            notice.room.chat_id,
            notice.room.thread_id,
            notice.part,
        )
        where = " WHERE pull_id = ? AND binding_id = ? AND chat = ? AND thread = ? AND part = ?"
        with self.db:
            if retry_at is None:
                self.db.execute("DELETE FROM pull_notices" + where, key)
            else:
                self.db.execute(
                    "UPDATE pull_notices SET next_at = ?, attempts = attempts + 1, "
                    "summary = COALESCE(?, summary)" + where,
                    (retry_at, summary, *key),
                )

    def set_issues_enabled(self, slug: str, enabled: bool) -> bool:
        with self.db:
            found = (
                self.db.execute(
                    "UPDATE projects SET issues_enabled = ? WHERE slug = ?", (enabled, slug)
                ).rowcount
                == 1
            )
            if not enabled:
                self.db.execute("DELETE FROM issue_jobs WHERE project_slug = ?", (slug,))
                self.db.execute("DELETE FROM issue_sync_requests WHERE project_slug = ?", (slug,))
            return found

    def enqueue_issue_sync(self, slug: str, room: Room, now: int) -> bool:
        with self.db:
            requested = self.db.execute(
                """INSERT INTO issue_sync_requests (project_slug, chat, thread)
                   SELECT slug, ?, ? FROM projects WHERE slug = ? AND issues_enabled
                   ON CONFLICT(project_slug) DO UPDATE SET
                       chat = excluded.chat, thread = excluded.thread""",
                (room.chat_id, room.thread_id, slug),
            ).rowcount
            if not requested:
                return False
            # Keep an existing job, its retries, and its original notification destination.
            self.db.execute(
                """INSERT INTO issue_jobs (project_slug, id, chat, thread, binding_id,
                                           created_at, next_at)
                   VALUES (?, ?, ?, ?, '', ?, ?) ON CONFLICT(project_slug) DO NOTHING""",
                (slug, uuid4().hex, room.chat_id, room.thread_id, now, now),
            )
            return True

    def due_issue_job(self, now: int) -> IssueJob | None:
        row = self.db.execute(
            """SELECT j.* FROM issue_jobs j JOIN projects p ON p.slug = j.project_slug
               LEFT JOIN issue_cooldowns c ON c.repository = p.repository COLLATE NOCASE
               WHERE j.next_at <= ? AND p.issues_enabled
                 AND COALESCE(c.ready_at, 0) <= ?
               ORDER BY j.next_at, j.id LIMIT 1""",
            (now, now),
        ).fetchone()
        if row is None:
            return None
        return IssueJob(
            row["id"],
            row["project_slug"],
            Room(row["chat"], row["thread"]),
            row["binding_id"],
            row["attempts"],
            row["created_at"],
        )

    def issue_job_current(self, job: IssueJob) -> bool:
        return (
            self.db.execute(
                """SELECT 1 FROM issue_jobs j JOIN projects p ON p.slug = j.project_slug
               WHERE j.project_slug = ? AND j.id = ? AND p.issues_enabled""",
                (job.project_slug, job.id),
            ).fetchone()
            is not None
        )

    def finish_issue_job(self, job: IssueJob) -> Room | None:
        with self.db:
            finished = self.db.execute(
                "DELETE FROM issue_jobs WHERE project_slug = ? AND id = ?",
                (job.project_slug, job.id),
            ).rowcount
            if not finished:
                return None
            request = self.db.execute(
                "DELETE FROM issue_sync_requests WHERE project_slug = ? RETURNING chat, thread",
                (job.project_slug,),
            ).fetchone()
            return Room(request["chat"], request["thread"]) if request else None

    def defer_issue_job(self, job: IssueJob, next_at: int) -> None:
        with self.db:
            self.db.execute(
                "UPDATE issue_jobs SET next_at = ?, attempts = attempts + 1"
                " WHERE project_slug = ? AND id = ?",
                (next_at, job.project_slug, job.id),
            )

    def record_issue_cooldown(self, repository: str, ready_at: int) -> None:
        with self.db:
            self.db.execute(
                """INSERT INTO issue_cooldowns VALUES (?, ?)
                   ON CONFLICT(repository) DO UPDATE SET
                   ready_at = max(issue_cooldowns.ready_at, excluded.ready_at)""",
                (repository, ready_at),
            )

    def record_issue_changes(
        self,
        job: IssueJob,
        *,
        created: int | None = None,
        updated: int | None = None,
        closed: int | None = None,
    ) -> None:
        with self.db:
            self.db.executemany(
                """INSERT INTO issue_job_changes (job_id, kind, issue_number)
                   SELECT id, ?, ? FROM issue_jobs WHERE project_slug = ? AND id = ?
                   ON CONFLICT DO NOTHING""",
                (
                    (kind, number, job.project_slug, job.id)
                    for kind, number in (
                        ("created", created),
                        ("updated", updated),
                        ("closed", closed),
                    )
                    if number is not None
                ),
            )

    def issue_changes(self, job: IssueJob) -> tuple[list[int], list[int], list[int]]:
        changes: dict[str, list[int]] = {"created": [], "updated": [], "closed": []}
        for row in self.db.execute(
            """SELECT c.kind, c.issue_number FROM issue_job_changes c
               JOIN issue_jobs j ON j.id = c.job_id
               WHERE j.project_slug = ? AND j.id = ? ORDER BY c.issue_number""",
            (job.project_slug, job.id),
        ):
            changes[row["kind"]].append(row["issue_number"])
        return changes["created"], changes["updated"], changes["closed"]

    def issue_links(self, slug: str) -> list[IssueLink]:
        return [
            IssueLink(
                row["project_slug"],
                row["key"],
                row["issue_number"],
                row["title"],
                row["summary"],
                row["comment_id"],
                bool(row["comment_pending"]),
            )
            for row in self.db.execute(
                "SELECT * FROM issue_links WHERE project_slug = ? ORDER BY key", (slug,)
            )
        ]

    def save_issue_link(self, link: IssueLink) -> None:
        with self.db:
            self.db.execute(
                """INSERT INTO issue_links VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(project_slug, key) DO UPDATE SET
                   issue_number = excluded.issue_number, title = excluded.title,
                   summary = excluded.summary, comment_id = excluded.comment_id,
                   comment_pending = excluded.comment_pending""",
                (
                    link.project_slug,
                    link.key,
                    link.issue_number,
                    link.title,
                    link.summary,
                    link.comment_id,
                    link.comment_pending,
                ),
            )

    def delete_issue_link(self, slug: str, key: str) -> None:
        with self.db:
            self.db.execute(
                "DELETE FROM issue_links WHERE project_slug = ? AND key = ?"
                " AND issue_number IS NULL",
                (slug, key),
            )

    def set_file(self, slug: str, path: str, allowed: bool) -> bool:
        with self.db:
            query = (
                "INSERT OR IGNORE INTO files VALUES (?, ?)"
                if allowed
                else "DELETE FROM files WHERE slug = ? AND path = ?"
            )
            return self.db.execute(query, (slug, path)).rowcount == 1

    def binding(self, room: Room) -> Binding | None:
        row = self.db.execute("SELECT * FROM bindings WHERE chat = ?", (room.chat_id,)).fetchone()
        if row is None:
            return None
        project = self.project(row["slug"])
        assert project is not None
        return Binding(row["id"], room, project)

    def bind(self, chat: int, slug: str) -> bool:
        with self.db:
            return (
                self.db.execute(
                    "INSERT OR IGNORE INTO bindings VALUES (?, ?, ?)", (chat, slug, uuid4().hex)
                ).rowcount
                == 1
            )

    def unbind(self, chat: int) -> bool:
        with self.db:
            removed = self.db.execute("DELETE FROM bindings WHERE chat = ?", (chat,)).rowcount == 1
            if removed:
                self.db.execute("DELETE FROM messages WHERE chat = ?", (chat,))
                self.db.execute(
                    "DELETE FROM operations WHERE chat = ? AND status <> 'staged'", (chat,)
                )
                self.db.execute("DELETE FROM pull_notices WHERE chat = ?", (chat,))
                self.db.execute("DELETE FROM review_work WHERE chat = ?", (chat,))
            return removed

    def poll_offset(self, now: int) -> int | None:
        row = self.db.execute("SELECT * FROM polling WHERE key = 1").fetchone()
        if row is None or now - row["last_at"] >= 6 * DAY:
            return None
        return int(row["last_id"]) + 1

    def ingest(self, updates: list[dict[str, Any]], now: int) -> None:
        if not updates:
            return
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO inbox VALUES (?, ?, ?)",
                ((int(update["update_id"]), now, json.dumps(update)) for update in updates),
            )
            self.db.execute(
                """INSERT INTO polling VALUES (1, ?, ?) ON CONFLICT(key)
                   DO UPDATE SET last_id = excluded.last_id, last_at = excluded.last_at""",
                (max(int(update["update_id"]) for update in updates), now),
            )

    def next_update(self) -> tuple[int, str] | None:
        row = self.db.execute(
            "SELECT id, payload FROM inbox WHERE payload IS NOT NULL ORDER BY id LIMIT 1"
        ).fetchone()
        return (int(row["id"]), str(row["payload"])) if row is not None else None

    def finish_update(self, update_id: int) -> None:
        with self.db:
            self.db.execute("UPDATE inbox SET payload = NULL WHERE id = ?", (update_id,))

    def remember(self, room: Room, note: Note) -> None:
        with self.db:
            self.db.execute(
                """INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(chat, thread, id) DO UPDATE SET
                   version = excluded.version, body = excluded.body,
                   queued_at = CASE WHEN excluded.queued_at IS NOT NULL
                       THEN COALESCE(messages.queued_at, excluded.queued_at) END
                   WHERE messages.version != excluded.version""",
                (
                    room.chat_id,
                    room.thread_id,
                    note.message_id,
                    note.version,
                    note.date,
                    note.text,
                    note.queued_at,
                    note.author_id,
                ),
            )

    def context(
        self,
        room: Room,
        now: int,
        through: int | None = None,
        *,
        include_ids: list[int] | None = None,
    ) -> list[Note]:
        rows = self.db.execute(
            """WITH scoped AS (
                   SELECT * FROM messages WHERE chat = ? AND thread = ? AND date > ?
                   AND (? IS NULL OR id <= ?)
               ), recent AS (SELECT * FROM scoped ORDER BY id DESC LIMIT ?)
               SELECT * FROM recent
               UNION
               SELECT * FROM scoped WHERE id IN (SELECT value FROM json_each(?))
               ORDER BY id""",
            (
                room.chat_id,
                room.thread_id,
                now - DAY,
                through,
                through,
                CONTEXT_MESSAGES,
                json.dumps(include_ids or []),
            ),
        ).fetchall()
        return [
            Note(
                row["id"], row["body"], row["version"], row["date"], row["queued_at"], row["author"]
            )
            for row in rows
        ]

    def review_message_ids(
        self, room: Room, now: int, *, since: int | None = None, include_paused: bool = True
    ) -> list[int]:
        return [
            int(row["id"])
            for row in self.db.execute(
                """SELECT m.id FROM messages m
                   LEFT JOIN review_paused p USING (chat, thread, id)
                   WHERE m.chat = ? AND m.thread = ? AND m.date > ?
                     AND (? OR m.queued_at <= ?) AND (? OR p.version IS NOT m.version)
                   ORDER BY m.id""",
                (
                    room.chat_id,
                    room.thread_id,
                    now - DAY if since is None else since,
                    since is not None,
                    now,
                    include_paused,
                ),
            )
        ]

    def invalidate_source(self, room: Room, message_id: int, version: int) -> None:
        rows = self.db.execute(
            """SELECT payload FROM operations WHERE chat = ? AND thread = ?
               AND status IN ('pending', 'replan')""",
            (room.chat_id, room.thread_id),
        ).fetchall()
        for row in rows:
            op = Operation.model_validate_json(row["payload"])
            cited = op.sources.get(message_id)
            if cited is not None and cited != version:
                op.status = "closed"
                op.next_at = None
                op.changes = {}
                self.save(op)

    def source_changed(self, op: Operation) -> bool:
        for message_id, version in op.sources.items():
            row = self.db.execute(
                "SELECT version FROM messages WHERE chat = ? AND thread = ? AND id = ?",
                (op.chat_id, op.thread_id, message_id),
            ).fetchone()
            if row is not None and row["version"] != version:
                return True
        return False

    def due_room(self, now: int) -> Room | None:
        row = self.db.execute(
            """SELECT chat, thread, ready_at FROM review_work WHERE ready_at <= ?
               UNION ALL
               SELECT m.chat, m.thread, min(m.queued_at) + ? AS ready_at FROM messages m
               LEFT JOIN review_work w USING (chat, thread)
               LEFT JOIN review_paused p USING (chat, thread, id)
               WHERE w.chat IS NULL AND p.version IS NOT m.version AND m.queued_at <= ?
               GROUP BY m.chat, m.thread
               ORDER BY ready_at, chat, thread LIMIT 1""",
            (now, self.update_interval_seconds, now - self.update_interval_seconds),
        ).fetchone()
        return Room(row["chat"], row["thread"]) if row else None

    def review_work(self, room: Room) -> ReviewWork | None:
        row = self.db.execute(
            "SELECT payload FROM review_work WHERE chat = ? AND thread = ?",
            (room.chat_id, room.thread_id),
        ).fetchone()
        return ReviewWork.model_validate_json(row["payload"]) if row else None

    def save_review_step(
        self,
        room: Room,
        work: ReviewWork | None,
        *,
        proposal: Operation | None = None,
        consumed: list[int] | None = None,
        paused: list[Note] | None = None,
    ) -> None:
        room_ids = (room.chat_id, room.thread_id)
        with self.db:
            if proposal is not None:
                self._save_operation(proposal)
            if consumed:
                self.db.execute(
                    """UPDATE messages SET queued_at = NULL WHERE chat = ? AND thread = ?
                       AND id IN (SELECT value FROM json_each(?))""",
                    (*room_ids, json.dumps(consumed)),
                )
            if paused:
                self.db.executemany(
                    """INSERT INTO review_paused VALUES (?, ?, ?, ?)
                       ON CONFLICT(chat, thread, id) DO UPDATE SET version = excluded.version""",
                    ((*room_ids, note.message_id, note.version) for note in paused),
                )
            if work and work.parts:
                ready_at = min(part.ready_at for part in work.parts)
                self.db.execute(
                    """INSERT INTO review_work VALUES (?, ?, ?, ?)
                       ON CONFLICT(chat, thread) DO UPDATE SET
                       ready_at = excluded.ready_at, payload = excluded.payload""",
                    (*room_ids, ready_at, work.model_dump_json()),
                )
            else:
                self.db.execute("DELETE FROM review_work WHERE chat = ? AND thread = ?", room_ids)

    def save(self, op: Operation) -> None:
        with self.db:
            self._save_operation(op)

    def replace_pull_operation(self, op: Operation, replacement: Operation | None) -> None:
        with self.db:
            self._save_operation(op)
            if replacement is not None:
                self._save_operation(replacement)

    def save_commit_attempt(self, op: Operation) -> None:
        assert op.status == "committing"
        with self.db:
            self._save_operation(op)
            self._record_commit_sequence(op.id)

    def _record_commit_sequence(self, operation_id: str) -> int:
        row = self.db.execute(
            """INSERT INTO issue_commit_attempts (operation_id) VALUES (?)
               ON CONFLICT(operation_id) DO UPDATE SET sequence = excluded.sequence
               RETURNING sequence""",
            (operation_id,),
        ).fetchone()
        return int(row["sequence"])

    def save_committed(
        self, op: Operation, project: Project, now: int, *, recovery_head: str | None = None
    ) -> None:
        assert op.status == "committed" and op.commit is not None
        with self.db:
            row = self.db.execute("SELECT status FROM operations WHERE id = ?", (op.id,)).fetchone()
            self._save_operation(op)
            if row is not None and row["status"] == "committed":
                return
            attempt = self.db.execute(
                "SELECT sequence FROM issue_commit_attempts WHERE operation_id = ?", (op.id,)
            ).fetchone()
            if attempt is None:
                # An ancestor can seed the first sync, but cannot supersede a known bot commit.
                if recovery_head is not None and recovery_head != op.commit:
                    newer = self.db.execute(
                        """SELECT 1 FROM issue_commit_watermarks WHERE project_slug = ?
                           UNION ALL SELECT 1 FROM issue_jobs
                               WHERE project_slug = ? AND binding_id <> '' LIMIT 1""",
                        (project.slug, project.slug),
                    ).fetchone()
                    if newer is not None:
                        return
                sequence = self._record_commit_sequence(op.id)
            else:
                sequence = int(attempt["sequence"])
            advanced = self.db.execute(
                """INSERT INTO issue_commit_watermarks (project_slug, sequence) VALUES (?, ?)
                   ON CONFLICT(project_slug) DO UPDATE SET sequence = excluded.sequence
                   WHERE excluded.sequence > issue_commit_watermarks.sequence""",
                (project.slug, sequence),
            ).rowcount
            if not advanced:
                return
            self.db.execute("DELETE FROM issue_jobs WHERE project_slug = ?", (project.slug,))
            self.db.execute(
                """INSERT INTO issue_jobs (project_slug, id, chat, thread, binding_id,
                                           created_at, next_at)
                   SELECT slug, ?, ?, ?, ?, ?, ? FROM projects WHERE slug = ? AND issues_enabled""",
                (op.id, op.chat_id, op.thread_id, op.binding_id, now, now, project.slug),
            )

    def _save_operation(self, op: Operation) -> None:
        self.db.execute(
            """INSERT INTO operations VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id)
               DO UPDATE SET status = excluded.status, next_at = excluded.next_at,
               payload = excluded.payload""",
            (
                op.id,
                op.chat_id,
                op.thread_id,
                op.created_at,
                op.status,
                op.next_at,
                op.model_dump_json(),
            ),
        )

    def operation(self, op_id: str) -> Operation | None:
        row = self.db.execute("SELECT payload FROM operations WHERE id = ?", (op_id,)).fetchone()
        return Operation.model_validate_json(row["payload"]) if row else None

    def link_proposal_message(self, op: Operation, message_id: int) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO proposal_messages VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (op.chat_id, op.thread_id, message_id, op.id),
            )

    def proposal_id_for_message(self, room: Room, message_id: int) -> str | None:
        row = self.db.execute(
            "SELECT operation_id FROM proposal_messages WHERE chat = ? AND thread = ? "
            "AND message_id = ?",
            (room.chat_id, room.thread_id, message_id),
        ).fetchone()
        return str(row["operation_id"]) if row else None

    def proposal_message_ids(self, op: Operation) -> list[int]:
        return [
            int(row["message_id"])
            for row in self.db.execute(
                "SELECT message_id FROM proposal_messages WHERE operation_id = ? "
                "ORDER BY message_id",
                (op.id,),
            )
        ]

    def due_operation(self, now: int) -> Operation | None:
        row = self.db.execute(
            "SELECT payload FROM operations WHERE next_at <= ? ORDER BY next_at, id LIMIT 1", (now,)
        ).fetchone()
        return Operation.model_validate_json(row["payload"]) if row else None

    def prune(self, now: int) -> None:
        with self.db:
            self.db.execute("DELETE FROM messages WHERE date <= ?", (now - DAY,))
            self.db.execute(
                "DELETE FROM inbox WHERE received_at <= ? AND payload IS NULL", (now - 2 * DAY,)
            )
            self.db.execute(
                "DELETE FROM operations WHERE status IN ('pending', 'closed') AND created_at <= ?",
                (now - DAY,),
            )
