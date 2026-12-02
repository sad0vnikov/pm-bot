import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from pm_bot.db import IssueJob, IssueLink, Store
from pm_bot.domain import Operation, Project, Room

ROOM = Room(-10034567890, 12)


def committed(operation_id: str) -> Operation:
    return Operation(
        id=operation_id,
        chat_id=ROOM.chat_id,
        thread_id=ROOM.thread_id,
        binding_id="binding",
        created_at=50,
        kind="explicit",
        status="committed",
        commit="new-sha",
        base="old-sha",
        explanation="Документы обновлены",
        paths=["docs.md"],
    )


def test_legacy_projects_default_to_enabled_and_preserve_their_settings(tmp_path: Path) -> None:
    database = tmp_path / "bot.sqlite3"
    legacy = sqlite3.connect(database)
    with legacy:
        legacy.executescript(
            """CREATE TABLE projects (
                   slug TEXT PRIMARY KEY, repository TEXT NOT NULL, branch TEXT NOT NULL
               );
               INSERT INTO projects VALUES ('legacy', 'org/repo', 'docs');
               CREATE TABLE files (
                   slug TEXT REFERENCES projects(slug), path TEXT NOT NULL,
                   PRIMARY KEY (slug, path)
               );
               INSERT INTO files VALUES ('legacy', 'docs.md');"""
        )
    legacy.close()

    store = Store(database)
    assert store.project("legacy") == Project("legacy", "org/repo", "docs", ("docs.md",))
    assert store.create_project("new", "org/new", "main")
    assert store.set_issues_enabled("legacy", False)
    assert not store.set_issues_enabled("missing", True)
    store.close()

    store = Store(database)
    assert store.project("legacy") == Project("legacy", "org/repo", "docs", ("docs.md",), False)
    assert store.project("new") == Project("new", "org/new", "main", ())
    store.close()


def test_commit_and_due_job_survive_restart_and_rescheduling(tmp_path: Path) -> None:
    database = tmp_path / "bot.sqlite3"
    store = Store(database)
    project = Project("p", "org/repo", "docs", ())
    assert store.create_project(project.slug, project.repository, project.branch)
    assert store.bind(ROOM.chat_id, project.slug)
    op = committed("first")
    store.save(op.model_copy(update={"status": "committing", "commit": None}))
    store.save_committed(op, project, 100)
    expected = IssueJob(op.id, project.slug, ROOM, "binding", 0, 100)
    store.record_issue_changes(expected, created=18, updated=17, closed=12)
    store.record_issue_changes(expected, created=18, closed=9)
    store.close()

    store = Store(database)
    assert store.operation(op.id) == op
    assert store.due_issue_job(99) is None
    assert store.due_issue_job(100) == expected
    assert store.issue_changes(expected) == ([18], [17], [9, 12])

    store.defer_issue_job(expected, 150)
    store.save_committed(op, project, 110)
    assert store.due_issue_job(149) is None
    assert store.due_issue_job(150) == replace(expected, attempts=1)

    store.save_committed(committed("second"), project, 160)
    next_job = replace(expected, id="second", created_at=160)
    assert not store.issue_job_current(expected)
    store.finish_issue_job(expected)
    store.defer_issue_job(expected, 999)
    store.record_issue_changes(expected, updated=1)
    assert store.issue_changes(expected) == ([], [], [])
    assert store.issue_changes(next_job) == ([], [], [])
    assert store.due_issue_job(160) == next_job
    assert store.issue_job_current(next_job)

    assert store.unbind(ROOM.chat_id)
    assert store.due_issue_job(160) == next_job
    store.finish_issue_job(next_job)
    assert store.due_issue_job(999) is None
    store.close()


def test_off_cancels_jobs_with_current_settings_and_preserves_links(tmp_path: Path) -> None:
    database = tmp_path / "bot.sqlite3"
    store = Store(database)
    project = Project("p", "org/repo", "docs", ())
    assert store.create_project(project.slug, project.repository, project.branch)
    pending = IssueLink("p", "key", None, "Заголовок", "Описание", None, comment_pending=True)
    store.save_issue_link(pending)
    store.save_committed(committed("first"), project, 100)
    job = store.due_issue_job(100)
    assert job is not None

    assert store.set_issues_enabled(project.slug, False)
    assert not store.issue_job_current(job)
    assert store.due_issue_job(100) is None
    op = committed("second")
    store.save_committed(op, project, 101)
    assert store.operation(op.id) == op
    assert store.due_issue_job(101) is None
    store.close()

    store = Store(database)
    assert store.issue_links(project.slug) == [pending]
    assert store.set_issues_enabled(project.slug, True)
    store.save_committed(op, project, 200)
    assert store.due_issue_job(200) is None

    confirmed = replace(pending, issue_number=17, comment_id=101, comment_pending=False)
    store.save_issue_link(confirmed)
    store.delete_issue_link(project.slug, pending.key)
    assert store.issue_links(project.slug) == [confirmed]
    rejected = replace(pending, key="rejected")
    store.save_issue_link(rejected)
    store.delete_issue_link(project.slug, rejected.key)
    assert store.issue_links(project.slug) == [confirmed]
    store.close()


def test_job_insert_failure_rolls_back_commit_and_keeps_previous_job(tmp_path: Path) -> None:
    store = Store(tmp_path / "bot.sqlite3")
    project = Project("p", "org/repo", "docs", ())
    assert store.create_project(project.slug, project.repository, project.branch)
    store.save_committed(committed("first"), project, 100)
    previous_job = store.due_issue_job(100)
    assert previous_job is not None
    store.record_issue_changes(previous_job, created=7)
    new_op = committed("second")
    unfinished = new_op.model_copy(update={"status": "committing", "commit": None})
    store.save(unfinished)
    store.db.execute(
        """CREATE TRIGGER reject_issue_job BEFORE INSERT ON issue_jobs
           BEGIN SELECT RAISE(ABORT, 'queue write interrupted'); END"""
    )

    with pytest.raises(sqlite3.IntegrityError, match="queue write interrupted"):
        store.save_committed(new_op, project, 101)

    assert store.operation(unfinished.id) == unfinished
    assert store.due_issue_job(101) == previous_job
    assert store.issue_changes(previous_job) == ([7], [], [])
    store.close()


@pytest.mark.parametrize("finished", [False, True])
def test_late_commit_recovery_keeps_newer_sync_with_equal_operation_times(
    tmp_path: Path, finished: bool
) -> None:
    database = tmp_path / "bot.sqlite3"
    store = Store(database)
    project = Project("p", "org/repo", "docs", ())
    assert store.create_project(project.slug, project.repository, project.branch)
    older = committed("zzz").model_copy(update={"commit": "first-sha"})
    newer = committed("aaa").model_copy(update={"base": "first-sha", "commit": "second-sha"})
    store.save_commit_attempt(older.model_copy(update={"status": "committing", "commit": None}))
    store.save(older.model_copy(update={"status": "uncertain", "commit": None}))
    store.save_commit_attempt(newer.model_copy(update={"status": "committing", "commit": None}))
    store.save_committed(newer, project, 100)
    job = store.due_issue_job(100)
    assert job is not None and job.id == newer.id
    store.record_issue_changes(job, created=7)
    if finished:
        store.finish_issue_job(job)
    store.close()

    store = Store(database)
    store.save_committed(older, project, 110, recovery_head="second-sha")
    assert store.operation(older.id) == older
    assert store.due_issue_job(110) == (None if finished else job)
    assert store.issue_changes(job) == (([], [], []) if finished else ([7], [], []))
    store.close()


def test_replanned_commit_gets_a_later_attempt_sequence(tmp_path: Path) -> None:
    store = Store(tmp_path / "bot.sqlite3")
    project = Project("p", "org/repo", "docs", ())
    assert store.create_project(project.slug, project.repository, project.branch)
    first = committed("first")
    store.save_commit_attempt(first.model_copy(update={"status": "committing", "commit": None}))
    store.save(first.model_copy(update={"status": "replan", "commit": None}))

    intervening = committed("intervening").model_copy(update={"commit": "intervening-sha"})
    store.save_commit_attempt(
        intervening.model_copy(update={"status": "committing", "commit": None})
    )
    store.save_committed(intervening, project, 100)

    replanned = first.model_copy(update={"base": "intervening-sha", "revisions": 1})
    store.save_commit_attempt(replanned.model_copy(update={"status": "committing", "commit": None}))
    store.save_committed(replanned, project, 101)
    job = store.due_issue_job(101)
    assert job is not None and job.id == first.id
    store.close()


@pytest.mark.parametrize("head", ["recovered-sha", "newer-sha"])
def test_legacy_recovery_schedules_first_issue_sync(tmp_path: Path, head: str) -> None:
    database = tmp_path / "bot.sqlite3"
    store = Store(database)
    project = Project("p", "org/repo", "docs", ())
    assert store.create_project(project.slug, project.repository, project.branch)
    recovered = committed("legacy").model_copy(update={"commit": "recovered-sha"})
    store.save(recovered.model_copy(update={"status": "uncertain", "commit": None}))
    store.db.executescript("DROP TABLE issue_commit_attempts; DROP TABLE issue_commit_watermarks;")
    store.close()

    store = Store(database)
    store.save_committed(recovered, project, 200, recovery_head=head)
    assert store.operation(recovered.id) == recovered
    job = store.due_issue_job(200)
    assert job is not None and job.id == recovered.id
    store.close()


@pytest.mark.parametrize("finished", [False, True])
def test_legacy_ancestor_does_not_replace_newer_bot_sync(tmp_path: Path, finished: bool) -> None:
    store = Store(tmp_path / "bot.sqlite3")
    project = Project("p", "org/repo", "docs", ())
    assert store.create_project(project.slug, project.repository, project.branch)
    recovered = committed("legacy").model_copy(update={"commit": "recovered-sha"})
    store.save(recovered.model_copy(update={"status": "uncertain", "commit": None}))
    newer = committed("newer")
    store.save_commit_attempt(newer.model_copy(update={"status": "committing", "commit": None}))
    store.save_committed(newer, project, 100)
    job = store.due_issue_job(100)
    assert job is not None and job.id == newer.id
    if finished:
        store.finish_issue_job(job)

    store.save_committed(recovered, project, 200, recovery_head=newer.commit)
    assert store.operation(recovered.id) == recovered
    assert store.due_issue_job(200) == (None if finished else job)
    store.close()
