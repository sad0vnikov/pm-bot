from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest

from pm_bot.db import IssueLink, Store
from pm_bot.domain import Issue, IssueComment, Operation, OutcomeUnknown, Project, Room
from pm_bot.github import GitHubNotSent, GitHubRetry
from pm_bot.issue_model import IssueEvidence, IssuePlan, IssueTask
from pm_bot.issues import IssueSync, marker

ROOM = Room(-100123, 42)
REPO = "org/repo"
PATH = "docs/plan.md"
LIST = "https://github.com/org/repo/issues/"
FIRST = "- [ ] Implement import"
SECOND = "- [ ] Add monitoring"
DONE = "- [x] #1 Implement import"
SHA = "a" * 40
FOLLOW_UP = "  - [ ] Show the row number for import errors"
FOLLOW_UP_TITLE = "Show the row number for import errors"


class GitHub:
    app_id = 501

    def __init__(self) -> None:
        self.sha = SHA
        self.docs: dict[str, str | None] = {PATH: FIRST}
        self.issues: dict[int, Issue] = {}
        self.parents: dict[int, int] = {}
        self.comments: dict[int, list[IssueComment]] = {}
        self.creates = 0
        self.patches = 0
        self.comment_creates = 0
        self.comment_patches = 0
        self.lose_create: Literal["committed", "missing"] | None = None
        self.lose_comment = False
        self.lose_comment_without_creation = False
        self.read_paths: list[str] = []
        self.reason: str | None = None
        self.after_create: Callable[[], object] | None = None
        self.after_get_issue: Callable[[], object] | None = None
        self.before_issue_patch: Callable[[], object] | None = None
        self.before_comment_patch: Callable[[], object] | None = None
        self.list_retry_count = 0
        self.list_retry_after: int | None = None
        self.issue_not_sent = False
        self.comment_not_sent = False

    async def head(self, project: Project) -> str:
        return self.sha

    async def read(self, project: Project, sha: str, paths: list[str]) -> dict[str, str | None]:
        assert sha == self.sha
        self.read_paths = paths
        return {path: self.docs.get(path) for path in paths}

    async def list_issues(self, project: Project) -> list[Issue]:
        if self.list_retry_count:
            self.list_retry_count -= 1
            raise GitHubRetry(self.list_retry_after)
        return list(self.issues.values())

    async def get_issue(self, project: Project, number: int) -> Issue:
        issue = self.issues[number]
        if self.after_get_issue:
            self.after_get_issue()
        return issue

    async def create_issue(
        self, project: Project, title: str, body: str, *, parent: int | None = None
    ) -> Issue:
        self.creates += 1
        if self.issue_not_sent:
            raise GitHubNotSent("connect")
        number = max(self.issues, default=0) + 1
        issue = Issue(number, title, body, "open", LIST + str(number), "app[bot]", self.app_id)
        if self.lose_create != "missing":
            self.issues[number] = issue
            if parent is not None:
                self.parents[number] = parent
        if self.after_create:
            self.after_create()
        if self.lose_create is not None:
            raise OutcomeUnknown("timeout")
        return issue

    async def get_issue_parent(self, project: Project, number: int) -> Issue | None:
        parent = self.parents.get(number)
        return self.issues[parent] if parent is not None else None

    async def create_sub_issue(self, project: Project, parent: int, title: str, body: str) -> int:
        assert parent in self.issues
        issue = await self.create_issue(project, title, body, parent=parent)
        return issue.number

    async def update_issue(
        self,
        project: Project,
        number: int,
        *,
        body: str | None = None,
        state_reason: Literal["completed", "not_planned"] | None = None,
    ) -> Issue:
        self.patches += 1
        self.reason = state_reason
        if self.before_issue_patch:
            self.before_issue_patch()
        original = self.issues[number]
        issue = replace(
            original,
            body=original.body if body is None else body,
            state="closed" if state_reason else original.state,
        )
        self.issues[number] = issue
        return issue

    async def issue_bot_login(self, project: Project) -> str:
        return "app[bot]"

    async def list_issue_comments(self, project: Project, number: int) -> list[IssueComment]:
        return list(self.comments.get(number, ()))

    async def create_issue_comment(self, project: Project, number: int, body: str) -> IssueComment:
        self.comment_creates += 1
        if self.comment_not_sent:
            raise GitHubNotSent("connect")
        if self.lose_comment_without_creation:
            raise OutcomeUnknown("timeout before comment appeared")
        comment = IssueComment(self.comment_creates, body, "app[bot]", self.app_id)
        self.comments.setdefault(number, []).append(comment)
        if self.lose_comment:
            raise OutcomeUnknown("timeout")
        return comment

    async def update_issue_comment(
        self, project: Project, comment_id: int, body: str
    ) -> IssueComment:
        self.comment_patches += 1
        if self.before_comment_patch:
            self.before_comment_patch()
        for items in self.comments.values():
            for index, item in enumerate(items):
                if item.id == comment_id:
                    items[index] = replace(item, body=body)
                    return items[index]
        raise AssertionError(comment_id)


class Planner:
    def __init__(self) -> None:
        self.output = IssuePlan(tasks=[])
        self.before_plan_return: Callable[[], object] | None = None
        self.seen: list[Issue] = []

    async def plan(
        self, documents: dict[str, str], issues: list[Issue], links: list[IssueLink]
    ) -> IssuePlan:
        self.seen = issues
        if self.before_plan_return is not None:
            self.before_plan_return()
        return self.output


def task(
    text: str,
    *,
    title: str = "Implement import",
    summary: str = "Support imports",
    status: Literal["open", "completed", "cancelled"] = "open",
    match: Literal["new", "existing", "ambiguous"] = "new",
    number: int | None = None,
    key: str | None = None,
) -> IssueTask:
    return IssueTask(
        title=title,
        summary=summary,
        status=status,
        evidence=[IssueEvidence(path=PATH, quote=text)],
        match=match,
        issue_number=number,
        link_key=key,
    )


class Scenario:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.store = Store(path)
        self.store.create_project("demo", REPO, "main")
        self.store.set_file("demo", PATH, True)
        self.store.set_file("demo", "docs/new.md", True)
        self.store.bind(ROOM.chat_id, "demo")
        self.github = GitHub()
        self.planner = Planner()
        self.notifications: list[tuple[Room, str]] = []
        self.now = 100
        self.seq = 0

    async def notify(self, room: Room, text: str) -> None:
        self.notifications.append((room, text))

    def enqueue(self, *tasks: IssueTask) -> None:
        self.seq += 1
        binding = self.store.binding(ROOM)
        assert binding is not None
        op = Operation(
            id=str(self.seq),
            chat_id=ROOM.chat_id,
            thread_id=ROOM.thread_id,
            binding_id=binding.id,
            created_at=self.now,
            kind="explicit",
            status="committed",
            base="base",
            explanation="update",
            paths=[PATH],
            commit=self.github.sha,
        )
        self.store.save_committed(op, binding.project, self.now)
        self.planner.output = IssuePlan(tasks=list(tasks))

    async def run(self) -> None:
        job = self.store.due_issue_job(self.now)
        assert job is not None
        sync = IssueSync(self.store, self.github, self.planner, self.notify, clock=lambda: self.now)
        await sync.resume(job)


@pytest.fixture
def scenario(tmp_path: Path) -> Scenario:
    return Scenario(tmp_path / "bot.sqlite3")


async def test_manual_issue_sync_runs_after_restart_and_reports_no_changes_on_repeat(
    scenario: Scenario,
) -> None:
    operator = Room(42, 18)
    scenario.planner.output = IssuePlan(tasks=[task(FIRST)])
    assert scenario.store.enqueue_issue_sync("demo", operator, scenario.now)
    scenario.store.close()
    scenario.store = Store(scenario.path)

    await scenario.run()

    assert scenario.github.read_paths == ["docs/new.md", PATH]
    assert scenario.github.creates == 1
    [(room, text)] = scenario.notifications
    assert room == operator and f"{LIST}1" in text
    assert scenario.store.due_issue_job(scenario.now) is None

    assert scenario.store.enqueue_issue_sync("demo", operator, scenario.now)
    await scenario.run()

    assert scenario.github.creates == 1
    assert scenario.notifications[-1] == (
        operator,
        "Синхронизация GitHub Issues для проекта demo\nИзменений нет.",
    )


async def test_manual_request_survives_replacement_of_automatic_job(scenario: Scenario) -> None:
    operator = Room(42)
    scenario.enqueue(task(FIRST))
    original = scenario.store.due_issue_job(scenario.now)
    assert original is not None
    assert scenario.store.enqueue_issue_sync("demo", operator, scenario.now)
    assert scenario.store.due_issue_job(scenario.now) == original

    scenario.enqueue(task(FIRST))
    assert not scenario.store.issue_job_current(original)
    assert scenario.store.finish_issue_job(original) is None
    await scenario.run()

    assert scenario.github.creates == 1
    assert [room for room, _ in scenario.notifications] == [ROOM, operator]
    assert all(f"{LIST}1" in text for _, text in scenario.notifications)


async def test_create_resync_and_explicit_close_of_owned_issue(scenario: Scenario) -> None:
    scenario.enqueue(task(FIRST))
    await scenario.run()
    github = scenario.github
    assert github.read_paths == ["docs/new.md", PATH]
    assert github.creates == 1
    assert github.issues[1].state == "open"
    assert f"/blob/{SHA}/{PATH}#L1" in github.comments[1][0].body
    assert "Сведения на момент создания" in github.issues[1].body
    assert scenario.notifications[0][0] == ROOM
    assert LIST + "1" in scenario.notifications[0][1]

    github.sha = "b" * 40
    scenario.enqueue(task(FIRST))
    await scenario.run()
    assert (github.creates, github.patches, github.comment_creates, github.comment_patches) == (
        1,
        0,
        1,
        0,
    )

    def add_maintainer_note() -> None:
        issue = github.issues[1]
        github.issues[1] = replace(issue, body="Maintainer note.\n\n" + issue.body)

    github.before_issue_patch = add_maintainer_note
    github.docs[PATH] = DONE
    scenario.enqueue(task(DONE, status="completed", match="existing", number=1))
    await scenario.run()
    assert github.reason == "completed"
    assert (await github.get_issue(Project("demo", REPO, "main", (PATH,)), 1)).state == "closed"
    assert github.issues[1].body.startswith("Maintainer note.")
    assert "Выполнена" in github.comments[1][0].body
    assert github.comment_patches == 1
    assert "Закрыты 1" in scenario.notifications[-1][1]


async def test_manual_match_edits_only_one_comment_and_keeps_status(scenario: Scenario) -> None:
    github = scenario.github
    github.issues[7] = Issue(7, "Import support", "Author's description", "open", LIST + "7", "dev")
    scenario.enqueue(task(FIRST, match="existing", number=7))
    await scenario.run()
    github.docs[PATH] = DONE.replace("#1", "#7")
    scenario.enqueue(task(DONE.replace("#1", "#7"), status="completed", match="existing", number=7))
    await scenario.run()

    assert (github.creates, github.patches, github.comment_creates, github.comment_patches) == (
        0,
        0,
        1,
        1,
    )
    assert github.issues[7].body == "Author's description"
    assert github.issues[7].state == "open"
    assert "Выполнена" in github.comments[7][0].body


async def test_nested_checklist_creates_parent_first_and_syncs_child_status(
    scenario: Scenario,
) -> None:
    github = scenario.github
    github.docs[PATH] = f"{FIRST}\n{FOLLOW_UP}"
    scenario.enqueue(task(FOLLOW_UP, title=FOLLOW_UP_TITLE), task(FIRST))
    await scenario.run()

    assert github.creates == 2
    assert github.issues[1].title == "Implement import"
    assert github.issues[2].title == FOLLOW_UP_TITLE
    assert github.parents == {2: 1}
    assert f"/blob/{SHA}/{PATH}#L2" in github.comments[2][0].body

    done = FOLLOW_UP.replace("[ ]", "[x]")
    github.docs[PATH] = f"{FIRST}\n{done}"
    scenario.enqueue(
        task(done, title=FOLLOW_UP_TITLE, match="existing", number=2, status="completed"),
        task(FIRST, match="existing", number=1),
    )
    await scenario.run()

    assert github.creates == 2
    assert github.issues[1].state == "open"
    assert github.issues[2].state == "closed"


async def test_sub_issue_create_recovers_after_restart_when_parent_is_explicit(
    scenario: Scenario,
) -> None:
    github = scenario.github
    github.issues[42] = Issue(42, "Import CSV", "", "open", LIST + "42")
    github.docs[PATH] = f"- [Import CSV]({LIST}42)\n{FOLLOW_UP}"
    github.lose_create = "committed"
    scenario.enqueue(task(FOLLOW_UP, title=FOLLOW_UP_TITLE))
    await scenario.run()

    assert scenario.store.issue_links("demo")[0].issue_number is None
    assert github.parents == {43: 42}
    scenario.store.close()
    scenario.store = Store(scenario.path)
    scenario.now += 60
    await scenario.run()

    assert github.creates == 1
    assert github.comment_creates == 1
    assert scenario.store.issue_links("demo")[0].issue_number == 43


@pytest.mark.parametrize("parent", ["- #42 or #43 Import", "- #99 Unknown", "- [ ] Import"])
async def test_sub_issue_with_unresolved_parent_is_skipped(scenario: Scenario, parent: str) -> None:
    github = scenario.github
    for number in (42, 43):
        github.issues[number] = Issue(number, "Import", "", "open", LIST + str(number))
    github.docs[PATH] = f"{parent}\n{FOLLOW_UP}\n{SECOND}"
    scenario.enqueue(task(FOLLOW_UP, title=FOLLOW_UP_TITLE), task(SECOND, title="Add monitoring"))
    await scenario.run()

    assert github.creates == 1
    assert github.issues[44].title == "Add monitoring"
    assert github.parents == {}
    assert "Пропущены" in scenario.notifications[0][1]


async def test_child_matched_to_a_different_parent_is_skipped(scenario: Scenario) -> None:
    github = scenario.github
    github.issues[42] = Issue(42, "Import CSV", "", "open", LIST + "42")
    github.issues[43] = Issue(43, "Import JSON", "", "open", LIST + "43")
    github.issues[44] = Issue(44, FOLLOW_UP_TITLE, "", "open", LIST + "44")
    github.parents[44] = 43
    github.docs[PATH] = f"- #42 Import CSV\n{FOLLOW_UP}"
    scenario.enqueue(task(FOLLOW_UP, title=FOLLOW_UP_TITLE, match="existing", number=44))
    await scenario.run()

    assert github.creates == 0
    assert github.comments == {}
    assert github.parents == {44: 43}


async def test_conflicting_refs_unknown_evidence_and_unconfirmed_terminal_status(
    scenario: Scenario,
) -> None:
    github = scenario.github
    for number in (1, 2):
        github.issues[number] = Issue(
            number, f"Task {number}", "", "open", LIST + str(number), "dev"
        )
    conflict = "- [ ] Decide #1 or #2"
    github.docs[PATH] = FIRST + "\n" + SECOND + "\n" + conflict
    scenario.enqueue(
        task(FIRST, match="ambiguous"),
        task(SECOND, status="completed", match="existing", number=1),
        task(conflict, match="existing", number=1),
        task("invented evidence"),
    )
    await scenario.run()
    assert (github.creates, github.patches, github.comment_creates) == (0, 0, 0)
    assert "Пропущены" in scenario.notifications[0][1]


async def test_unknown_issue_create_recovers_after_restart(scenario: Scenario) -> None:
    scenario.github.lose_create = "committed"
    scenario.enqueue(task(FIRST))
    await scenario.run()
    assert scenario.store.issue_links("demo")[0].issue_number is None
    scenario.store.close()
    scenario.store = Store(scenario.path)
    scenario.now += 60
    await scenario.run()

    assert scenario.github.creates == 1
    assert scenario.github.comment_creates == 1
    assert scenario.store.issue_links("demo")[0].issue_number == 1
    assert LIST + "1" in scenario.notifications[0][1]


async def test_unconfirmed_creation_is_never_reposted(scenario: Scenario) -> None:
    scenario.github.lose_create = "missing"
    scenario.enqueue(task(FIRST))
    for _ in range(3):
        await scenario.run()
        scenario.now += 60
    revised = "- [ ] Implement import for CSV files"
    scenario.github.docs[PATH] = revised
    scenario.enqueue(task(revised))
    await scenario.run()
    assert scenario.github.creates == 1
    assert scenario.store.issue_links("demo")[0].issue_number is None
    assert "пока не подтвердил" in scenario.notifications[0][1]


async def test_comment_create_recovers_once_after_unknown_result(scenario: Scenario) -> None:
    scenario.github.issues[7] = Issue(7, "Import", "Own", "open", LIST + "7", "dev")
    scenario.github.lose_comment = True
    scenario.enqueue(task(FIRST, match="existing", number=7))
    await scenario.run()
    assert scenario.store.issue_links("demo")[0].comment_pending
    scenario.now += 60
    await scenario.run()
    assert scenario.github.comment_creates == 1
    assert not scenario.store.issue_links("demo")[0].comment_pending
    assert LIST + "7" in scenario.notifications[0][1]


async def test_off_during_planning_cancels_writes_and_stale_notification(
    scenario: Scenario,
) -> None:
    scenario.enqueue(task(FIRST))
    scenario.planner.before_plan_return = lambda: scenario.store.set_issues_enabled("demo", False)
    await scenario.run()
    assert scenario.store.due_issue_job(scenario.now) is None
    assert scenario.github.creates == 0
    assert not scenario.notifications


async def test_stale_snapshot_replans_and_unbound_chat_receives_no_notification(
    scenario: Scenario,
) -> None:
    scenario.enqueue(task(FIRST))
    scenario.planner.before_plan_return = lambda: setattr(scenario.github, "sha", "b" * 40)
    await scenario.run()
    assert scenario.github.creates == 0
    scenario.store.unbind(ROOM.chat_id)
    scenario.planner.before_plan_return = None
    scenario.now += 60
    await scenario.run()
    assert scenario.github.creates == 1
    assert not scenario.notifications


async def test_partial_quote_cannot_hide_local_ref_or_support_terminal_status(
    scenario: Scenario,
) -> None:
    github = scenario.github
    github.issues[7] = Issue(7, "Import changes", "Own", "open", LIST + "7", "dev")
    github.docs[PATH] = "- [ ] #7 Implement import with a completed badge"
    scenario.enqueue(task("Implement import with a completed badge", status="completed"))
    await scenario.run()
    assert github.comment_creates == 0

    scenario.enqueue(task("Implement import with a completed badge"))
    await scenario.run()
    assert (github.creates, github.comment_creates) == (0, 1)
    assert 7 in github.comments


async def test_ambiguous_and_foreign_markdown_links_never_modify_local_issue(
    scenario: Scenario,
) -> None:
    github = scenario.github
    github.issues[7] = Issue(7, "Import", "Own", "open", LIST + "7", "dev")
    foreign = "- [ ] Add monitoring [#7](https://github.com/other/repo/issues/7)"
    local = "- [ ] Add import [#7](https://github.com/org/repo/issues/7)"
    github.docs[PATH] = foreign + "\n" + local
    scenario.enqueue(
        task(foreign, match="existing", number=7),
        task(local, match="ambiguous", number=7),
    )
    await scenario.run()
    assert (github.creates, github.comment_creates) == (0, 0)
    assert "— 2." in scenario.notifications[0][1]


async def test_status_suffix_can_cancel_existing_bot_issue(scenario: Scenario) -> None:
    scenario.enqueue(task(FIRST))
    await scenario.run()
    text = "- [ ] #1 Implement import — отменено"
    scenario.github.docs[PATH] = text
    scenario.enqueue(task(text, status="cancelled", match="existing", number=1))
    await scenario.run()
    assert scenario.github.reason == "not_planned"
    assert scenario.github.issues[1].state == "closed"


async def test_commit_during_write_reports_changes_and_cancels_the_rest(
    scenario: Scenario,
) -> None:
    github = scenario.github
    github.docs[PATH] = FIRST + "\n" + SECOND
    scenario.enqueue(task(FIRST), task(SECOND, title="Add monitoring"))
    github.after_create = lambda: scenario.enqueue(task(FIRST))
    await scenario.run()

    assert github.creates == 1
    assert LIST + "1" in scenario.notifications[0][1]
    assert scenario.store.due_issue_job(scenario.now) is not None
    await scenario.run()
    assert github.creates == 1


async def test_old_owned_description_is_left_intact_when_sync_moves_to_comment(
    scenario: Scenario,
) -> None:
    scenario.enqueue(task(FIRST))
    await scenario.run()
    github = scenario.github
    link = scenario.store.issue_links("demo")[0]
    legacy = f"Maintainer note.\n\n{marker(link, 'start')}\nOld text\n{marker(link, 'end')}"
    github.issues[1] = replace(github.issues[1], body=legacy)
    github.comments.clear()
    github.docs[PATH] = DONE
    scenario.enqueue(task(DONE, status="completed", match="existing", number=1))
    await scenario.run()

    assert github.issues[1].body == legacy
    assert github.reason == "completed"
    assert len(github.comments[1]) == 1
    assert "Выполнена" in github.comments[1][0].body


async def test_branch_change_during_get_issue_prevents_close(scenario: Scenario) -> None:
    scenario.enqueue(task(FIRST))
    await scenario.run()
    github = scenario.github
    # The comment already describes the proposed outcome. Only the close needs a write.
    comment = github.comments[1][0]
    github.comments[1][0] = replace(comment, body=comment.body.replace("Открыта", "Выполнена"))
    github.docs[PATH] = DONE
    github.after_get_issue = lambda: setattr(github, "sha", "b" * 40)
    scenario.enqueue(task(DONE, status="completed", match="existing", number=1))
    await scenario.run()

    assert github.issues[1].state == "open"
    assert github.patches == 0
    assert github.comment_patches == 0


@pytest.mark.parametrize("fence", ["~~~", "\x60\x60\x60"])
async def test_fence_with_info_string_stays_open(scenario: Scenario, fence: str) -> None:
    scenario.enqueue(task(FIRST))
    await scenario.run()
    github = scenario.github
    github.docs[PATH] = f"{fence}markdown\n{fence}text\n{DONE}\n{fence}"
    scenario.enqueue(task(DONE, status="completed", match="existing", number=1))
    await scenario.run()

    assert github.patches == 0
    assert github.comment_patches == 0
    assert github.issues[1].state == "open"
    assert "Пропущены" in scenario.notifications[-1][1]

    github.docs[PATH] = f"{fence}markdown\n{fence} \t\n{DONE}"
    scenario.enqueue(task(DONE, status="completed", match="existing", number=1))
    await scenario.run()
    assert github.patches == 1


@pytest.mark.parametrize(
    ("document", "closed"),
    [
        (f"Example:\n\n    {DONE}\n", False),
        (f"- Example:\n\n    ~~~md\n    {DONE}\n    ~~~\n", False),
        (f"> ```md\n> {DONE}\n> ```\n", False),
        (f"- Parent\n    {DONE}\n", True),
    ],
)
async def test_markdown_structure_distinguishes_code_and_nested_checklists(
    scenario: Scenario, document: str, closed: bool
) -> None:
    scenario.enqueue(task(FIRST))
    await scenario.run()
    scenario.github.docs[PATH] = document
    scenario.enqueue(task(DONE, status="completed", match="existing", number=1))
    await scenario.run()

    assert scenario.github.issues[1].state == ("closed" if closed else "open")


async def test_pending_comment_does_not_prevent_later_close(scenario: Scenario) -> None:
    scenario.github.lose_comment_without_creation = True
    scenario.enqueue(task(FIRST))
    await scenario.run()
    assert scenario.store.issue_links("demo")[0].comment_pending

    scenario.github.docs[PATH] = DONE
    scenario.enqueue(task(DONE, status="completed", match="existing", number=1))
    await scenario.run()

    assert scenario.github.issues[1].state == "closed"
    assert scenario.github.comment_creates == 1
    assert not scenario.github.comments


async def test_secondary_rate_limit_without_header_uses_exponential_backoff(
    scenario: Scenario,
) -> None:
    github = scenario.github
    github.list_retry_count = 2
    scenario.enqueue(task(FIRST))
    await scenario.run()

    scenario.now += 59
    assert scenario.store.due_issue_job(scenario.now) is None
    scenario.now += 1
    await scenario.run()
    scenario.now += 119
    assert scenario.store.due_issue_job(scenario.now) is None
    scenario.now += 1
    await scenario.run()
    assert github.creates == 1


async def test_new_commit_and_restart_preserve_retry_after(scenario: Scenario) -> None:
    scenario.github.list_retry_count = 1
    scenario.github.list_retry_after = 120
    start = scenario.now
    scenario.enqueue(task(FIRST))
    await scenario.run()
    assert scenario.store.due_issue_job(start + 119) is None

    scenario.now += 1
    scenario.enqueue(task(FIRST))
    scenario.store.close()
    scenario.store = Store(scenario.path)
    assert scenario.store.due_issue_job(start + 119) is None

    scenario.now = start + 120
    await scenario.run()
    assert scenario.github.creates == 1


async def test_failed_connection_releases_issue_and_comment_creation_reservations(
    scenario: Scenario,
) -> None:
    github = scenario.github
    github.issue_not_sent = True
    scenario.enqueue(task(FIRST))
    await scenario.run()

    assert not scenario.store.issue_links("demo")
    github.issue_not_sent = False
    github.comment_not_sent = True
    scenario.now += 15
    await scenario.run()

    link = scenario.store.issue_links("demo")[0]
    assert link.issue_number == 1
    assert not link.comment_pending
    github.comment_not_sent = False
    scenario.now += 30
    await scenario.run()
    assert (github.creates, github.comment_creates) == (2, 2)
    assert len(github.comments[1]) == 1


async def test_manual_removal_of_owner_marker_during_comment_update_prevents_close(
    scenario: Scenario,
) -> None:
    scenario.enqueue(task(FIRST))
    await scenario.run()
    github = scenario.github
    github.docs[PATH] = DONE

    def change_description() -> None:
        github.issues[1] = replace(github.issues[1], body="Maintainer took over this issue.")

    github.before_comment_patch = change_description
    scenario.enqueue(task(DONE, status="completed", match="existing", number=1))
    await scenario.run()

    assert github.comment_patches == 1
    assert github.patches == 0
    assert github.issues[1].state == "open"


async def test_superseded_creation_keeps_initial_summary_and_source(scenario: Scenario) -> None:
    github = scenario.github
    scenario.enqueue(task(FIRST))
    github.after_create = lambda: scenario.enqueue()
    await scenario.run()

    github.docs[PATH] = SECOND
    await scenario.run()
    assert github.creates == 1
    assert github.comment_creates == 0
    assert "Support imports" in github.issues[1].body
    assert f"/blob/{SHA}/{PATH}#L1" in github.issues[1].body
