import asyncio
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest

from pm_bot.bot import Bot
from pm_bot.db import Store
from pm_bot.domain import (
    Conflict,
    Decision,
    EditPlan,
    FileEdit,
    Note,
    Operation,
    OutcomeUnknown,
    Project,
    PullRequest,
    Replacement,
    Room,
    ServiceError,
)
from pm_bot.github import CommitLookup
from pm_bot.main import process
from pm_bot.model import EditorContextTooLarge
from pm_bot.telegram import Entity, Update

ALPHA = Room(-100123450001, 12)
BETA = Room(-100123450002)
GAMMA = Room(-100123450003)
PRIVATE = Room(42)
BOT_ID = 1234
REQUIREMENTS = "docs/requirements.md"
CHECKLIST = "docs/checklist.md"


@dataclass
class FakeTelegram:
    messages: list[tuple[Room, str]] = field(default_factory=list)
    documents: list[tuple[Room, str, str, str | None]] = field(default_factory=list)
    fail_file: str | None = None
    last_document_id: int = 100_000
    keyboards: dict[tuple[Room, int], tuple[tuple[str, str], ...]] = field(default_factory=dict)
    captions: dict[tuple[Room, int], str] = field(default_factory=dict)
    callback_answers: list[tuple[str, str]] = field(default_factory=list)
    fail_caption: bool = False

    async def send(self, room: Room, text: str) -> None:
        self.messages.append((room, text))

    async def answer_callback(self, callback_id: str, text: str = "") -> None:
        self.callback_answers.append((callback_id, text))

    async def edit_caption(self, room: Room, message_id: int, caption: str) -> None:
        if self.fail_caption:
            raise ServiceError("caption unavailable")
        self.captions[room, message_id] = caption
        self.keyboards.pop((room, message_id), None)

    async def document(
        self,
        room: Room,
        path: str,
        content: str,
        mime: Literal["text/markdown", "text/plain"],
        *,
        caption: str | None = None,
        buttons: tuple[tuple[str, str], ...] = (),
    ) -> int:
        if path == self.fail_file:
            raise ServiceError("delivery error")
        self.documents.append((room, path, content, caption))
        self.last_document_id += 1
        if buttons:
            self.keyboards[room, self.last_document_id] = buttons
        return self.last_document_id


class FakeGitHub:
    def __init__(self) -> None:
        self.snapshots: dict[str, dict[str, dict[str, str]]] = {
            "org/alpha": {"base": {REQUIREMENTS: "# Поиск\nСрок — TBD.\n"}},
            "org/gamma": {"base": {REQUIREMENTS: "# Оплата\n"}},
        }
        self.heads = {repo: "base" for repo in self.snapshots}
        self.commits: list[tuple[str, str, str]] = []
        self.branches: dict[tuple[str, str], str] = {}
        self.parents: dict[tuple[str, str], str] = {}
        self.pulls: dict[tuple[str, int], tuple[str, PullRequest]] = {}
        self.merged_commits: dict[tuple[str, int], dict[str, str]] = {}
        self.timeout_after_commit = False
        self.timeout_after_branch = False
        self.timeout_after_pull = False
        self.conflict_once = False
        self.before_commit: Callable[[], None] | None = None

    async def head(self, project: Project) -> str:
        branch = await self.branch_head(project)
        assert branch is not None
        return branch

    async def branch_head(self, project: Project) -> str | None:
        if project.branch.startswith("pm-bot/"):
            return self.branches.get((project.repository, project.branch))
        return self.heads[project.repository]

    async def create_branch(self, project: Project, base: str) -> None:
        key = (project.repository, project.branch)
        assert key not in self.branches
        self.branches[key] = base
        if self.timeout_after_branch:
            self.timeout_after_branch = False
            raise OutcomeUnknown("Branch response lost")

    def set_head(self, project: Project, sha: str) -> None:
        if project.branch.startswith("pm-bot/"):
            self.branches[project.repository, project.branch] = sha
        else:
            self.heads[project.repository] = sha

    async def read(self, project: Project, sha: str, paths: list[str]) -> dict[str, str | None]:
        snapshot = self.snapshots[project.repository][sha]
        return {path: snapshot.get(path) for path in paths}

    async def commit(
        self, project: Project, base: str, operation_id: str, changes: dict[str, str]
    ) -> str:
        repository = project.repository
        if self.before_commit is not None:
            action, self.before_commit = self.before_commit, None
            action()
        if self.conflict_once:
            self.conflict_once = False
            self.snapshots[repository]["external"] = {
                **self.snapshots[repository][base],
                "authors.md": "Правка коллеги\n",
                REQUIREMENTS: "# Правка коллеги\nСрок — TBD.\n",
            }
            self.parents[repository, "external"] = base
            self.set_head(project, "external")
        if await self.branch_head(project) != base:
            raise Conflict("Changed branch")
        sha = f"commit-{len(self.commits) + 1}"
        self.snapshots[repository][sha] = {**self.snapshots[repository][base], **changes}
        self.commits.append((repository, operation_id, sha))
        self.parents[repository, sha] = base
        self.set_head(project, sha)
        if self.timeout_after_commit:
            self.timeout_after_commit = False
            raise OutcomeUnknown("Response lost")
        return sha

    async def lookup(self, project: Project, base: str, operation_id: str) -> CommitLookup:
        head = await self.head(project)
        history = self.history(project.repository, head)
        found = next(
            (
                sha
                for repo, key, sha in self.commits
                if repo == project.repository and key == operation_id and sha in history
            ),
            None,
        )
        return CommitLookup(found, base in history, head)

    def history(self, repo: str, sha: str) -> list[str]:
        chain = [sha]
        while (repo, sha) in self.parents:
            sha = self.parents[repo, sha]
            chain.append(sha)
        return chain

    async def find_pull(self, project: Project, branch: str) -> PullRequest | None:
        return next(
            (
                pr
                for (repo, _), (ref, pr) in self.pulls.items()
                if repo == project.repository and ref == branch
            ),
            None,
        )

    async def get_pull(self, project: Project, number: int, branch: str) -> PullRequest:
        stored_branch, pr = self.pulls[project.repository, number]
        assert stored_branch == branch
        return pr

    async def create_pull(self, project: Project, branch: str) -> PullRequest:
        assert await self.find_pull(project, branch) is None
        number = len(self.pulls) + 1
        pr = PullRequest(number, "open", self.branches[project.repository, branch])
        self.pulls[project.repository, number] = (branch, pr)
        if self.timeout_after_pull:
            self.timeout_after_pull = False
            raise OutcomeUnknown("PR response lost")
        return pr

    async def pull_commits(self, project: Project, number: int) -> dict[str, str]:
        return self.merged_commits[project.repository, number]

    async def includes_commit(self, project: Project, commit: str, tip: str) -> bool:
        return commit in self.history(project.repository, tip)

    def resolve_pull(
        self,
        repo: str,
        number: int,
        state: Literal["merged", "closed"] = "merged",
        method: Literal["merge", "squash", "rebase"] = "merge",
    ) -> None:
        branch, pr = self.pulls[repo, number]
        tip = self.branches[repo, branch]
        if state == "closed":
            self.pulls[repo, number] = (branch, replace(pr, state=state, head=tip))
            return
        chain = set(self.history(repo, tip)) - set(self.history(repo, self.heads[repo]))
        sha = f"{method}-{number}"
        self.snapshots[repo][sha] = self.snapshots[repo][tip].copy()
        self.parents[repo, sha] = tip if method == "merge" else self.heads[repo]
        self.heads[repo] = sha
        self.merged_commits[repo, number] = {
            commit: f"PM-Bot-Operation: {op_id}"
            for repository, op_id, commit in self.commits
            if repository == repo and commit in chain
        }
        self.pulls[repo, number] = (branch, replace(pr, state=state, head=tip, merge_commit=sha))


class FakeEditor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, list[str]]] = []
        self.originals: list[dict[str, str | None]] = []
        self.summary_diffs: list[str] = []
        self.fail_summary = False

    async def classify(
        self,
        mode: str,
        request: str,
        notes: list[Note],
        trigger_ids: list[int],
        paths: tuple[str, ...],
    ) -> Decision:
        messages = [note.text for note in notes]
        self.calls.append((mode, request, messages))
        if mode == "proactive" and not any("решили:" in value for value in messages):
            return Decision(action="ignore", explanation="", paths=[], source_ids=[])
        if request == "уточнить":
            return Decision(action="clarify", explanation="Какой срок?", paths=[], source_ids=[])
        wanted = ["outside.md"] if request == "вне списка" else list(paths)
        return Decision(
            action="change", explanation="Фиксация срока", paths=wanted, source_ids=trigger_ids[-1:]
        )

    async def edit(
        self, decision: Decision, request: str, notes: list[Note], originals: dict[str, str | None]
    ) -> EditPlan:
        self.originals.append(originals)
        edits = []
        for path, text in originals.items():
            if text is None:
                edits.append(FileEdit(path=path, new_file="# Чеклист\n", replacements=[]))
            elif "TBD" in text:
                edits.append(
                    FileEdit(
                        path=path,
                        new_file=None,
                        replacements=[Replacement(before="TBD", after="пятница")],
                    )
                )
        return EditPlan(explanation="Зафиксировали срок.", files=edits)

    async def summarize_changes(self, diff: str) -> str:
        self.summary_diffs.append(diff)
        if self.fail_summary:
            raise ServiceError("model unavailable")
        additions = [
            line[1:]
            for line in diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        return "Кратко\n" + "\n".join(additions)


class LimitedReviewEditor(FakeEditor):
    def __init__(self, budget: int) -> None:
        super().__init__()
        self.budget = budget
        self.invalid_ids: set[int] = set()
        self.attempts: list[tuple[list[int], list[int]]] = []

    async def classify(
        self,
        mode: str,
        request: str,
        notes: list[Note],
        trigger_ids: list[int],
        paths: tuple[str, ...],
    ) -> Decision:
        self.attempts.append((trigger_ids, [note.message_id for note in notes]))
        if sum(len(note.text) for note in notes) > self.budget:
            raise EditorContextTooLarge("exceeded context")
        decision = await super().classify(mode, request, notes, trigger_ids, paths)
        if self.invalid_ids.intersection(trigger_ids):
            decision.paths = ["outside.md"]
        return decision


class AppendEditor(FakeEditor):
    async def edit(
        self, decision: Decision, request: str, notes: list[Note], originals: dict[str, str | None]
    ) -> EditPlan:
        original = originals[REQUIREMENTS]
        assert original is not None
        line = request or notes[-1].text
        return EditPlan(
            explanation="Зафиксировано решение",
            files=[
                FileEdit(
                    path=REQUIREMENTS,
                    new_file=None,
                    replacements=[Replacement(before=original, after=original + line + "\n")],
                )
            ],
        )


class Scenario:
    def __init__(self, path: Path) -> None:
        self.database = path
        self.store = Store(path)
        self.telegram = FakeTelegram()
        self.github = FakeGitHub()
        self.editor = FakeEditor()
        self.time = 10_000_000
        self.update_number = 0
        self.bot = Bot(
            self.store,
            self.telegram,
            self.github,
            self.editor,
            username="docsbot",
            telegram_id=BOT_ID,
            project_operator_id=42,
            bind_admin_username="lead_pm",
            clock=lambda: self.time,
        )

    def reopen(self) -> None:
        self.store.close()
        self.store = self.bot.store = self.bot.pulls.store = Store(self.database)

    def update(
        self,
        room: Room,
        text: str,
        *,
        username: str | None = "member",
        user_id: int = 72,
        edited: int | None = None,
        reply: str | dict[str, object] | None = None,
        anonymous: bool = False,
    ) -> Update:
        self.update_number += 1
        chat = {"id": room.chat_id, "type": "private" if room == PRIVATE else "supergroup"}
        message: dict[str, object] = {
            "message_id": edited or self.update_number,
            "date": self.time,
            "chat": chat,
            "text": text,
            "from": {"id": user_id, "username": username, "is_bot": False},
            "is_topic_message": bool(room.thread_id),
            "message_thread_id": room.thread_id or None,
        }
        if isinstance(reply, str):
            message["reply_to_message"] = {"text": reply, "message_id": 1}
        elif reply is not None:
            message["reply_to_message"] = reply
        if anonymous:
            message["sender_chat"] = chat
        return Update.model_validate(
            {
                "update_id": self.update_number,
                "edited_message" if edited else "message": message,
            }
        )

    async def say(self, room: Room, text: str, **kwargs: object) -> Update:
        update = self.update(room, text, **kwargs)  # type: ignore[arg-type]
        await self.bot.handle(update)
        return update

    async def click(self, room: Room, message_id: int, data: str) -> str:
        self.update_number += 1
        callback_id = f"callback-{self.update_number}"
        await self.bot.handle(
            Update.model_validate(
                {
                    "update_id": self.update_number,
                    "callback_query": {
                        "id": callback_id,
                        "from": {"id": 72},
                        "data": data,
                        "message": {
                            "message_id": message_id,
                            "date": self.time,
                            "chat": {"id": room.chat_id, "type": "supergroup"},
                            "from": {"id": BOT_ID, "is_bot": True},
                            "is_topic_message": bool(room.thread_id),
                            "message_thread_id": room.thread_id or None,
                        },
                    },
                }
            )
        )
        answered_id, text = self.telegram.callback_answers[-1]
        assert answered_id == callback_id
        return text

    async def setup_chats(self, *, approval: bool = False) -> None:
        for name in ("alpha", "gamma"):
            await self.say(PRIVATE, f"/project_create {name} org/{name} main", user_id=42)
            await self.say(PRIVATE, f"/project_file_add {name} {REQUIREMENTS}", user_id=42)
        await self.say(PRIVATE, f"/project_file_add alpha {CHECKLIST}", user_id=42)
        for room, project in ((ALPHA, "alpha"), (BETA, "alpha"), (GAMMA, "gamma")):
            await self.say(room, f"/bind {project}", username="Lead_PM")
        if approval:
            await self.say(PRIVATE, "/project_approval alpha on", user_id=42)

    async def merge(self, project: str = "alpha") -> int:
        await self.bot.poll_pulls(self.time)
        pull = self.store.active_pull(project)
        assert pull is not None and pull.number is not None
        self.github.resolve_pull(f"org/{project}", pull.number)
        self.time += 60
        await self.bot.poll_pulls(self.time)
        return pull.number

    async def legacy_update(self, room: Room) -> Operation:
        update = self.update(room, "/update Зафиксируй срок")
        binding = self.store.binding(room)
        assert binding is not None
        note = Note(update.update_id, "Зафиксируй срок", update.update_id, self.time, None, 72)
        op = await self.bot.prepare(
            binding, f"legacy-{update.update_id}", "explicit", [update.update_id], notes=[note]
        )
        assert op is not None
        op.via_pull = False
        op.originals = {}
        op.attempts = 1
        self.store.save_commit_attempt(op)
        await self.github.commit(binding.project, op.base, op.id, op.changes)
        return op

    async def due(self) -> str:
        operation = self.store.due_operation(self.time)
        assert operation is not None
        await self.bot.resume(operation)
        return operation.id

    async def finish_ready_review(self, room: Room = ALPHA) -> None:
        while self.store.review_work(room) is not None and self.store.due_room(self.time) == room:
            await self.bot.review(room)

    async def decision(self, room: Room = ALPHA) -> str:
        await self.say(room, "решили: срок — пятница")
        self.time += self.store.update_interval_seconds
        assert self.store.due_room(self.time) == room
        await self.bot.review(room)
        return await self.due()


@pytest.fixture
def scenario(tmp_path: Path) -> Iterator[Scenario]:
    example = Scenario(tmp_path / "bot.sqlite3")
    yield example
    example.store.close()


async def test_binding_username_only_and_operator_is_separate(scenario: Scenario) -> None:
    s = scenario
    await s.say(PRIVATE, "/project_create alpha org/alpha main", username="lead_pm")
    assert s.store.project("alpha") is None
    await s.say(PRIVATE, "/project_create alpha org/alpha main", user_id=42)
    await s.say(ALPHA, "/bind alpha", user_id=42)
    await s.say(ALPHA, "/bind alpha", username=None)
    await s.say(ALPHA, "/bind alpha", username="lead_pm", anonymous=True)
    assert s.store.binding(ALPHA) is None
    s.bot.bind_admin_username = ""
    await s.say(ALPHA, "/bind alpha", username="lead_pm")
    assert s.store.binding(ALPHA) is None
    s.bot.bind_admin_username = "lead_pm"
    await s.say(ALPHA, "/bind alpha", username="LEAD_PM")
    await s.say(ALPHA, "/unbind", username="administrator")
    assert s.store.binding(ALPHA) is not None
    await s.say(ALPHA, "/unbind", username="lead_pm")
    assert s.store.binding(ALPHA) is None


async def test_project_issues_is_a_private_operator_command(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    await s.say(PRIVATE, "/project_issues alpha", user_id=42)
    assert s.telegram.messages[-1] == (
        PRIVATE,
        "Синхронизация GitHub Issues для проекта alpha включена.",
    )

    await s.say(PRIVATE, "/project_issues alpha off", username="lead_pm")
    assert "доступна оператору" in s.telegram.messages[-1][1]
    await s.say(ALPHA, "/project_issues alpha off", user_id=42)
    binding = s.store.binding(ALPHA)
    assert binding is not None and binding.project.issues_enabled

    await s.say(PRIVATE, "/project_issues alpha off", user_id=42, username=None)
    assert s.telegram.messages[-1] == (
        PRIVATE,
        "Синхронизация GitHub Issues для проекта alpha выключена.",
    )
    binding = s.store.binding(BETA)
    assert binding is not None and not binding.project.issues_enabled
    other_project = s.store.binding(GAMMA)
    assert other_project is not None and other_project.project.issues_enabled

    await s.say(PRIVATE, "/project_issues alpha on", user_id=42)
    binding = s.store.binding(ALPHA)
    assert binding is not None and binding.project.issues_enabled


async def test_manual_issue_sync_needs_an_enabled_project_and_private_operator(
    scenario: Scenario,
) -> None:
    s = scenario
    await s.say(PRIVATE, "/project_create alpha org/alpha main", user_id=42)
    command = "/project_issues alpha sync"
    await s.say(PRIVATE, command, user_id=42)
    assert "Добавьте разрешённые Markdown-файлы" in s.telegram.messages[-1][1]
    await s.say(PRIVATE, f"/project_file_add alpha {REQUIREMENTS}", user_id=42)
    await s.say(PRIVATE, command)
    assert "доступна оператору" in s.telegram.messages[-1][1]
    await s.say(ALPHA, command, user_id=42)
    assert s.store.due_issue_job(s.time) is None

    await s.say(PRIVATE, "/project_issues alpha off", user_id=42)
    await s.say(PRIVATE, command, user_id=42)
    assert "/project_issues alpha on" in s.telegram.messages[-1][1]
    assert s.store.due_issue_job(s.time) is None
    await s.say(PRIVATE, "/project_issues alpha on", user_id=42)
    assert s.store.due_issue_job(s.time) is None

    await s.say(PRIVATE, command, user_id=42)
    job = s.store.due_issue_job(s.time)
    assert job is not None and (job.project_slug, job.room) == ("alpha", PRIVATE)
    assert "принят" in s.telegram.messages[-1][1]
    await s.say(PRIVATE, command, user_id=42)
    assert s.store.due_issue_job(s.time) == job
    assert not s.github.commits


@pytest.mark.parametrize("flow", ["update", "review"])
@pytest.mark.parametrize("enabled", [True, False])
async def test_issue_job_is_queued_only_after_a_confirmed_merge(
    scenario: Scenario, flow: Literal["update", "review"], enabled: bool
) -> None:
    s = scenario
    await s.setup_chats(approval=flow == "review")
    if not enabled:
        await s.say(PRIVATE, "/project_issues alpha off", user_id=42)
    if flow == "review":
        await s.say(ALPHA, "решили: срок — пятница")
        await s.say(ALPHA, "/review")
        proposal = await s.due()
        assert not s.github.commits
        assert s.store.due_issue_job(s.time) is None
        await s.say(ALPHA, f"/approve {proposal}")
    else:
        await s.say(ALPHA, "/update Зафиксируй срок")

    [(_, op_id, _)] = s.github.commits
    assert s.store.due_issue_job(s.time) is None
    await s.merge()
    job = s.store.due_issue_job(s.time)
    if enabled:
        assert job is not None
        assert job.id.startswith("pull:") and job.project_slug == "alpha"
        s.store.finish_issue_job(job)
    else:
        assert job is None

    count = len(s.telegram.documents)
    await s.say(ALPHA, f"/resend {op_id}")
    assert {room for room, _, _, _ in s.telegram.documents[count:]} == {ALPHA}
    assert s.store.due_issue_job(s.time) is None
    assert len(s.github.commits) == 1


async def test_shared_repository_independent_chat_context_and_delivery(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    other_topic = Room(ALPHA.chat_id, 13)
    await s.say(ALPHA, "Подробность альфы")
    await s.say(other_topic, "Чужая тема")
    await s.say(GAMMA, "Подробность гаммы")
    update = await s.say(ALPHA, "/update Зафиксируй срок")
    await s.bot.handle(update)
    [(repository, op_id, _)] = s.github.commits
    assert repository == "org/alpha"
    assert not s.telegram.captions
    assert not s.telegram.documents
    assert "Чужая тема" not in s.editor.calls[-1][2]
    await s.say(BETA, "/update Проверь срок")
    assert "пятница" in (s.editor.originals[-1][REQUIREMENTS] or "")
    assert "Подробность альфы" not in s.editor.calls[-1][2]
    await s.say(GAMMA, "/update Проверь оплату")
    assert s.editor.originals[-1] == {REQUIREMENTS: "# Оплата\n"}
    assert "Подробность гаммы" in s.editor.calls[-1][2]
    assert len(s.github.commits) == 1
    assert s.github.heads["org/alpha"] == "base"
    await s.merge()
    await s.say(ALPHA, f"/resend {op_id}")
    assert {room for room, _, _, _ in s.telegram.documents} == {ALPHA}
    assert {path for _, path, _, _ in s.telegram.documents} == {
        REQUIREMENTS,
        CHECKLIST,
        "pr-1.diff",
    }


async def test_reply_and_mention_with_utf16_offsets(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    await s.say(ALPHA, "/update уточнить")
    assert "Какой срок?" in s.telegram.messages[-1][1]
    update = s.update(ALPHA, "🚲 @docsbot обнови срок", reply="договорились на пятницу")
    assert update.message
    update.message.entities = [Entity(type="mention", offset=3, length=8)]
    await s.bot.handle(update)
    assert len(s.github.commits) == 1
    assert "договорились на пятницу" in s.editor.calls[-1][1]


async def test_proactive_approval_rejection_and_chat_scope(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    await s.say(ALPHA, "Может, пятница?")
    s.time += 3599
    assert s.store.due_room(s.time) is None
    s.time += 1
    assert s.store.due_room(s.time) == ALPHA
    await s.bot.review(ALPHA)
    assert s.store.due_operation(s.time) is None

    rejected = await s.decision()
    assert s.telegram.documents[-1][1] == f"{rejected}.diff"
    await s.say(ALPHA, f"/reject {rejected}")
    await s.say(ALPHA, f"/approve {rejected}")
    assert not s.github.commits

    proposal = await s.decision()
    await s.say(BETA, f"/approve {proposal}")
    assert not s.github.commits
    message_count = len(s.telegram.messages)
    await s.say(ALPHA, f"/approve {proposal}")
    assert len(s.telegram.messages) == message_count
    await s.say(ALPHA, f"/approve {proposal}")
    assert len(s.github.commits) == 1


async def test_hourly_batch_and_approval_after_newer_proposal(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    await s.say(ALPHA, "решили: срок — пятница")
    for i in range(120):
        s.time += 20
        await s.say(ALPHA, f"Деталь обсуждения {i}")
        assert s.store.due_room(s.time) is None
    s.time += 1200
    assert s.store.due_room(s.time) == ALPHA
    await s.bot.review(ALPHA)
    first = await s.due()
    first_message = s.telegram.last_document_id
    assert len(s.telegram.documents) == 1
    assert len(s.editor.calls) == 1
    assert len(s.editor.calls[0][2]) == 121
    assert s.store.due_room(s.time) is None

    s.time += 3600
    assert await s.decision() != first
    s.store.prune(s.time)
    assert await s.click(ALPHA, first_message, f"approve:{first}") == ""
    assert [operation for _, operation, _ in s.github.commits] == [first]


async def test_manual_review_uses_recent_messages_and_requires_approval(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    old = await s.say(ALPHA, "Сообщение из предыдущего часа")
    s.time += 3601
    await s.say(Room(ALPHA.chat_id, 13), "Сообщение из другой темы")
    discussion = ["решили: срок — пятница", *(f"Деталь обсуждения {i}" for i in range(120))]
    for text in discussion:
        await s.say(ALPHA, text)

    await s.say(ALPHA, "/review@docsbot")
    proposal = await s.due()
    assert not s.github.commits
    assert s.telegram.documents[-1][:2] == (ALPHA, f"{proposal}.diff")
    assert s.editor.calls == [("proactive", "", discussion)]
    assert s.store.review_message_ids(ALPHA, s.time) == [old.update_id]

    await s.say(ALPHA, "/review")
    assert "уже подготовлено" in s.telegram.messages[-1][1]
    assert len(s.editor.calls) == 1
    assert s.store.due_operation(s.time) is None

    assert await s.click(ALPHA, s.telegram.last_document_id, f"approve:{proposal}") == ""
    assert [operation for _, operation, _ in s.github.commits] == [proposal]


@pytest.mark.parametrize("manual", [False, True])
async def test_oversized_review_splits_into_proposals(scenario: Scenario, manual: bool) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    text = "решили: срок — пятница"
    editor = LimitedReviewEditor(2 * len(text))
    s.bot.editor = editor
    trigger_ids = [(await s.say(ALPHA, text)).update_id for _ in range(4)]
    if manual:
        await s.say(ALPHA, "/review")
    else:
        s.time += s.store.update_interval_seconds
        await s.bot.review(ALPHA)
    await s.finish_ready_review()

    assert editor.attempts[0] == (trigger_ids, trigger_ids)
    proposed = []
    while s.store.due_operation(s.time) is not None:
        op = s.store.operation(await s.due())
        assert op is not None
        proposed.extend(op.trigger_ids)
    assert sorted(proposed) == trigger_ids
    assert s.store.review_message_ids(ALPHA, s.time) == []
    assert s.store.due_operation(s.time) is None


async def test_review_trims_auxiliary_context_before_splitting(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    old = await s.say(ALPHA, "Длинное предыдущее обсуждение. " * 20)
    s.time += s.store.update_interval_seconds
    await s.bot.review(ALPHA)
    assert s.store.review_message_ids(ALPHA, s.time) == []

    text = "решили: срок — пятница"
    editor = LimitedReviewEditor(2 * len(text))
    s.bot.editor = editor
    trigger_ids = [(await s.say(ALPHA, text)).update_id for _ in range(2)]
    s.time += s.store.update_interval_seconds
    await s.bot.review(ALPHA)
    await s.finish_ready_review()

    assert editor.attempts == [
        (trigger_ids, [old.update_id, *trigger_ids]),
        (trigger_ids, trigger_ids),
    ]
    proposal = s.store.operation(await s.due())
    assert proposal and proposal.trigger_ids == trigger_ids
    assert s.store.review_message_ids(ALPHA, s.time) == []
    assert s.store.due_operation(s.time) is None


async def test_review_proposal_can_replan_with_trimmed_context(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    await s.say(ALPHA, "Длинное предыдущее обсуждение. " * 20)
    s.time += s.store.update_interval_seconds
    await s.bot.review(ALPHA)

    text = "решили: срок — пятница"
    s.bot.editor = LimitedReviewEditor(len(text))
    trigger = await s.say(ALPHA, text)
    s.time += s.store.update_interval_seconds
    await s.bot.review(ALPHA)
    await s.finish_ready_review()
    original_id = await s.due()

    s.github.conflict_once = True
    await s.say(ALPHA, f"/approve {original_id}")
    assert await s.due() == original_id
    replacement = s.store.operation(await s.due())
    assert replacement and replacement.id != original_id
    assert replacement.trigger_ids == [trigger.update_id]
    assert replacement.base == "external"


async def test_review_retains_oversized_message_and_processes_other_messages(
    scenario: Scenario,
) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    text = "решили: срок — пятница"
    s.bot.editor = LimitedReviewEditor(len(text))
    first = await s.say(ALPHA, text)
    oversized = await s.say(ALPHA, text * 5)
    last = await s.say(ALPHA, text)
    s.time += s.store.update_interval_seconds
    await s.bot.review(ALPHA)
    await s.finish_ready_review()

    assert s.store.review_message_ids(ALPHA, s.time) == [oversized.update_id]
    assert s.store.due_room(s.time) is None
    assert "Лимит контекста" in s.telegram.messages[-1][1]
    proposals = [s.store.operation(await s.due()) for _ in range(2)]
    assert {tuple(op.trigger_ids) for op in proposals if op} == {
        (first.update_id,),
        (last.update_id,),
    }

    new = await s.say(ALPHA, text)
    s.time += s.store.update_interval_seconds
    assert s.store.due_room(s.time) == ALPHA
    await s.bot.review(ALPHA)
    await s.finish_ready_review()
    proposal = s.store.operation(await s.due())
    assert proposal and proposal.trigger_ids == [new.update_id]
    assert s.store.review_message_ids(ALPHA, s.time) == [oversized.update_id]


async def test_review_retains_batch_whose_plan_is_invalid(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    text = "решили: срок — пятница"
    editor = LimitedReviewEditor(4 * len(text))
    s.bot.editor = editor
    invalid = await s.say(ALPHA, text)
    editor.invalid_ids.add(invalid.update_id)
    valid = await s.say(ALPHA, text)
    s.time += s.store.update_interval_seconds
    await s.bot.review(ALPHA)
    await s.finish_ready_review()

    proposal = s.store.operation(await s.due())
    assert proposal and proposal.trigger_ids == [valid.update_id]
    assert s.store.review_message_ids(ALPHA, s.time) == [invalid.update_id]
    assert s.store.due_room(s.time) is None
    for _ in range(2):
        s.time += 60
        await s.finish_ready_review()

    assert sum(ids == [invalid.update_id] for ids, _ in editor.attempts) == 3
    assert s.store.review_work(ALPHA) is None
    assert s.store.review_message_ids(ALPHA, s.time) == [invalid.update_id]
    assert s.store.due_room(s.time + 60) is None


@pytest.mark.parametrize("half_width", [2, 32])
async def test_review_keeps_confirmation_context_across_split_and_restart(
    scenario: Scenario, tmp_path: Path, half_width: int
) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    question, answer = "Срок на пятницу?", "Подтверждаю"
    budget = 2 if half_width == 2 else half_width + 1

    class ConfirmationEditor(FakeEditor):
        async def classify(
            self,
            mode: str,
            request: str,
            notes: list[Note],
            trigger_ids: list[int],
            paths: tuple[str, ...],
        ) -> Decision:
            if len(notes) > budget:
                raise EditorContextTooLarge("exceeded context")
            evidence = [note.message_id for note in notes if note.text in {question, answer}]
            if len(evidence) == 2:
                return Decision(
                    action="change",
                    explanation="Срок",
                    paths=list(paths),
                    source_ids=evidence,
                )
            return Decision(action="ignore", explanation="", paths=[], source_ids=[])

    s.bot.editor = ConfirmationEditor()
    for _ in range(half_width - 1):
        await s.say(ALPHA, "Другая тема")
    first = await s.say(ALPHA, question)
    second = await s.say(ALPHA, answer)
    for _ in range(half_width - 1):
        await s.say(ALPHA, "Следующая тема")
    s.time += s.store.update_interval_seconds
    await s.bot.review(ALPHA)
    assert s.store.review_work(ALPHA) is not None

    s.store.close()
    s.store = s.bot.store = s.bot.pulls.store = Store(tmp_path / "bot.sqlite3")
    await s.finish_ready_review()
    proposal = s.store.operation(await s.due())
    assert proposal and proposal.trigger_ids[0] == second.update_id
    assert set(proposal.sources) == {first.update_id, second.update_id}
    assert s.store.due_operation(s.time) is None

    s.github.conflict_once = True
    await s.say(ALPHA, f"/approve {proposal.id}")
    assert await s.due() == proposal.id
    replacement = s.store.operation(await s.due())
    assert replacement and replacement.base == "external"
    assert replacement.sources == proposal.sources


async def test_telegram_worker_services_commands_between_review_parts(
    scenario: Scenario, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = scenario
    await s.setup_chats()
    for index in range(32):
        await s.say(ALPHA, f"Обсуждение {index}")
    s.time += s.store.update_interval_seconds
    monkeypatch.setattr("pm_bot.main.time", SimpleNamespace(time=lambda: s.time))
    help_received = asyncio.Event()
    all_attempts_at_help = []
    original_send = s.telegram.send

    class CountingEditor(LimitedReviewEditor):
        async def classify(
            self,
            mode: str,
            request: str,
            notes: list[Note],
            trigger_ids: list[int],
            paths: tuple[str, ...],
        ) -> Decision:
            if not self.attempts:
                command = s.update(BETA, "/help")
                s.store.ingest([command.model_dump(by_alias=True)], s.time)
            return await super().classify(mode, request, notes, trigger_ids, paths)

    editor = CountingEditor(28)
    s.bot.editor = editor

    async def send(room: Room, text: str) -> None:
        await original_send(room, text)
        if room == BETA and "/review" in text:
            all_attempts_at_help.append(len(editor.attempts))
            help_received.set()

    monkeypatch.setattr(s.telegram, "send", send)
    worker = asyncio.create_task(process(s.store, s.bot))
    try:
        await asyncio.wait_for(help_received.wait(), timeout=3)
        assert all_attempts_at_help == [1]
        assert s.store.review_work(ALPHA) is not None
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


async def test_manual_review_reports_when_there_are_no_changes(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    await s.say(ALPHA, "/review")
    assert "сообщений для разбора" in s.telegram.messages[-1][1]
    await s.say(ALPHA, "Может, пятница?")
    await s.say(ALPHA, "/review")
    assert "не нашла правок" in s.telegram.messages[-1][1]
    assert s.store.due_operation(s.time) is None
    assert s.store.review_message_ids(ALPHA, s.time) == []


async def test_approval_reply_uses_the_replied_proposal_in_the_same_topic(
    scenario: Scenario,
) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    await s.decision()
    proposal = await s.decision()
    reply = {"message_id": s.telegram.last_document_id}

    await s.say(ALPHA, "/approve")
    assert "Ответьте /approve" in s.telegram.messages[-1][1]
    await s.say(Room(ALPHA.chat_id, 99), "/approve", reply=reply)
    await s.say(BETA, "/approve", reply=reply)
    assert not s.github.commits

    message_count = len(s.telegram.messages)
    await s.say(ALPHA, "/approve@docsbot", reply=reply)
    assert len(s.telegram.messages) == message_count
    assert "Правка согласована" in s.telegram.captions[ALPHA, reply["message_id"]]
    await s.say(ALPHA, "/approve", reply=reply)
    assert [operation for _, operation, _ in s.github.commits] == [proposal]


async def test_approval_reply_accepts_old_proposals_only_from_the_bot(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    proposal = await s.decision()
    reply = {
        "message_id": 456,
        "caption": f"Предложение {proposal}\n/approve {proposal}",
        "document": {"file_name": f"{proposal}.diff"},
    }

    await s.say(ALPHA, "/approve", reply={**reply, "from": {"id": 72}})
    await s.say(ALPHA, "/approve", reply={**reply, "from": {"id": 999, "is_bot": True}})
    assert not s.github.commits

    await s.say(ALPHA, "/approve", reply={**reply, "from": {"id": BOT_ID, "is_bot": True}})
    assert [operation for _, operation, _ in s.github.commits] == [proposal]
    assert "Правка согласована" in s.telegram.captions[ALPHA, 456]


async def test_proposal_buttons_update_the_original_diff(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    rejected = await s.decision()
    rejected_message = s.telegram.last_document_id
    proposal = await s.decision()
    proposal_message = s.telegram.last_document_id
    buttons = s.telegram.keyboards[ALPHA, proposal_message]
    assert buttons == (("✅", f"approve:{proposal}"), ("❌", f"reject:{proposal}"))
    message_count = len(s.telegram.messages)

    assert await s.click(ALPHA, rejected_message, f"approve:{proposal}")
    assert await s.click(Room(ALPHA.chat_id, 99), proposal_message, f"approve:{proposal}")
    assert await s.click(ALPHA, rejected_message, f"reject:{rejected}") == ""
    assert "отклонено" in s.telegram.captions[ALPHA, rejected_message]
    assert (ALPHA, rejected_message) not in s.telegram.keyboards
    assert await s.click(ALPHA, rejected_message, f"approve:{rejected}")
    assert not s.github.commits

    assert await s.click(ALPHA, proposal_message, buttons[0][1]) == ""
    assert [operation for _, operation, _ in s.github.commits] == [proposal]
    caption = s.telegram.captions[ALPHA, proposal_message]
    assert "Правка согласована" in caption
    assert (ALPHA, proposal_message) not in s.telegram.keyboards
    assert len(s.telegram.messages) == message_count
    assert [path for _, path, _, _ in s.telegram.documents] == [
        f"{rejected}.diff",
        f"{proposal}.diff",
    ]
    await s.merge()
    await s.say(ALPHA, f"/resend {proposal}")
    assert [path for _, path, _, _ in s.telegram.documents[-2:]] == [CHECKLIST, REQUIREMENTS]
    assert await s.click(ALPHA, proposal_message, buttons[0][1])
    assert len(s.github.commits) == 1


async def test_button_approval_recovers_a_timed_out_commit(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    proposal = await s.decision()
    message_id = s.telegram.last_document_id
    s.github.timeout_after_commit = True
    assert await s.click(ALPHA, message_id, f"approve:{proposal}") == ""
    assert "Правка согласована" in s.telegram.captions[ALPHA, message_id]
    s.time += 60
    assert proposal == await s.due()
    assert len(s.github.commits) == 1
    assert [path for _, path, _, _ in s.telegram.documents] == [f"{proposal}.diff"]


async def test_approval_acknowledges_by_message_if_the_diff_cannot_be_edited(
    scenario: Scenario,
) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    proposal = await s.decision()
    s.telegram.fail_caption = True

    await s.say(ALPHA, f"/approve {proposal}")
    assert "Правка согласована" in s.telegram.messages[-1][1]
    assert [path for _, path, _, _ in s.telegram.documents] == [f"{proposal}.diff"]


async def test_unbind_discards_context_and_pending_operations(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    proposal = await s.decision()
    await s.say(ALPHA, "/unbind", username="lead_pm")
    await s.say(ALPHA, "/bind gamma", username="lead_pm")
    await s.say(ALPHA, f"/approve {proposal}")
    assert s.store.operation(proposal) is None
    assert s.store.context(ALPHA, s.time) == []
    assert not s.github.commits


async def test_rejects_file_outside_allowlist(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    await s.say(ALPHA, "/update вне списка")
    assert "разрешённых" in s.telegram.messages[-1][1]
    assert not s.github.commits
    assert not s.editor.originals


async def test_explicit_replans_on_conflict(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    s.github.conflict_once = True
    await s.say(ALPHA, "/update Обнови требования")
    assert not s.github.commits
    await s.due()
    await s.due()
    assert len(s.github.commits) == 1
    _, _, sha = s.github.commits[0]
    assert "authors.md" in s.github.snapshots["org/alpha"][sha]
    assert len(s.editor.originals) == 2


async def test_proactive_conflict_requires_fresh_approval(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    first = await s.decision()
    original_message = s.telegram.last_document_id
    s.github.conflict_once = True
    await s.say(ALPHA, f"/approve {first}")
    assert first == await s.due()
    assert "Предложение пересмотрено" in s.telegram.captions[ALPHA, original_message]
    assert (ALPHA, original_message) not in s.telegram.keyboards
    second = await s.due()
    assert first != second
    await s.say(ALPHA, f"/approve {first}")
    assert not s.github.commits
    await s.say(ALPHA, f"/approve {second}")
    assert len(s.github.commits) == 1


async def test_recovers_github_timeout_and_resends_from_original_commit(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    s.github.timeout_after_commit = True
    await s.say(ALPHA, "/update Зафиксируй срок")
    assert len(s.github.commits) == 1
    assert not s.telegram.documents
    s.time += 60
    op_id = await s.due()
    assert op_id is not None
    assert not s.telegram.documents
    await s.merge()
    s.telegram.documents.clear()
    s.github.heads["org/alpha"] = "base"
    await s.say(BETA, f"/resend {op_id}")
    assert not s.telegram.documents
    s.telegram.fail_file = REQUIREMENTS
    await s.say(ALPHA, f"/resend {op_id}")
    assert [path for _, path, _, _ in s.telegram.documents] == [CHECKLIST]

    op = s.store.operation(op_id)
    assert op is not None
    op.next_at = s.time
    s.store.save(op)
    s.telegram.fail_file = None
    assert await s.due() == op_id
    assert [path for _, path, _, _ in s.telegram.documents] == [CHECKLIST]

    message_count = len(s.telegram.messages)
    await s.say(ALPHA, f"/resend {op_id}")
    assert [path for _, path, _, _ in s.telegram.documents] == [CHECKLIST, REQUIREMENTS]
    await s.say(ALPHA, f"/resend {op_id}")
    assert [path for _, path, _, _ in s.telegram.documents[-2:]] == [CHECKLIST, REQUIREMENTS]
    assert len(s.telegram.documents) == 4
    assert len(s.telegram.messages) == message_count
    assert len(s.github.commits) == 1


async def test_resend_recovers_an_uncertain_commit_and_sends_files(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    op = await s.legacy_update(ALPHA)
    op_id = op.id
    await s.bot.uncertain(op)
    assert not s.telegram.documents
    assert s.store.due_issue_job(s.time) is None

    await s.say(ALPHA, f"/resend {op_id}")
    assert [path for _, path, _, _ in s.telegram.documents] == [CHECKLIST, REQUIREMENTS]
    assert len(s.github.commits) == 1
    job = s.store.due_issue_job(s.time)
    assert job is not None and job.id == op_id


async def test_resend_of_an_older_commit_keeps_issue_job_in_newer_room(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    old = await s.legacy_update(ALPHA)
    [(_, old_id, old_sha)] = s.github.commits
    await s.bot.uncertain(old)

    s.github.snapshots["org/alpha"]["external"] = {
        **s.github.snapshots["org/alpha"][old_sha],
        REQUIREMENTS: "# Второе решение\nСрок — TBD.\n",
    }
    s.github.heads["org/alpha"] = "external"
    s.github.parents["org/alpha", "external"] = old_sha
    new = await s.legacy_update(BETA)
    await s.bot.resume(new)

    await s.say(ALPHA, f"/resend {old_id}")
    job = s.store.due_issue_job(s.time)
    assert job is not None and job.id == new.id and job.room == BETA
    assert [(room, path) for room, path, _, _ in s.telegram.documents] == [
        (ALPHA, CHECKLIST),
        (ALPHA, REQUIREMENTS),
    ]


async def test_resend_recovers_legacy_commit_after_an_external_change(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    op = await s.legacy_update(ALPHA)
    [(_, op_id, sha)] = s.github.commits
    await s.bot.uncertain(op)
    with s.store.db:
        s.store.db.execute("DELETE FROM issue_commit_attempts WHERE operation_id = ?", (op_id,))
    s.github.snapshots["org/alpha"]["external"] = {
        **s.github.snapshots["org/alpha"][sha],
        "authors.md": "Правка коллеги\n",
    }
    s.github.heads["org/alpha"] = "external"
    s.github.parents["org/alpha", "external"] = sha

    await s.say(ALPHA, f"/resend {op_id}")

    job = s.store.due_issue_job(s.time)
    assert job is not None and job.id == op_id and job.room == ALPHA
    assert [path for _, path, _, _ in s.telegram.documents] == [CHECKLIST, REQUIREMENTS]


async def test_proposal_after_edit_needs_new_evidence(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    proposal = await s.decision()
    op = s.store.operation(proposal)
    assert op
    await s.say(ALPHA, "Срок ещё обсуждаем", edited=next(iter(op.sources)))
    await s.say(ALPHA, f"/approve {proposal}")
    assert not s.github.commits


async def test_reply_only_uses_source_as_edit_request(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    await s.say(ALPHA, "/update", reply="Приняли срок в пятницу.")
    assert "Приняли срок в пятницу." in s.editor.calls[-1][1]
    assert len(s.github.commits) == 1


async def test_worker_handles_durable_update_and_acks_without_duplicate_commit(
    scenario: Scenario,
) -> None:
    import asyncio
    import time
    from contextlib import suppress

    from pm_bot.main import process

    s = scenario
    s.time = int(time.time())
    await s.setup_chats()
    update = s.update(ALPHA, "/update Обнови требования").model_dump(by_alias=True)
    s.store.ingest([update, update], s.time)
    task = asyncio.create_task(process(s.store, s.bot))
    try:
        async with asyncio.timeout(2):
            while s.store.next_update():
                await asyncio.sleep(0.01)
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    assert len(s.github.commits) == 1
    assert not s.telegram.documents


@pytest.mark.parametrize("method", ["merge", "squash", "rebase"])
async def test_default_batches_updates_and_delivers_each_topics_diff_after_merge(
    scenario: Scenario, method: Literal["merge", "squash", "rebase"]
) -> None:
    s = scenario
    await s.setup_chats()
    editor = AppendEditor()
    s.bot.editor = editor
    other_topic = Room(ALPHA.chat_id, 13)
    s.telegram.messages.clear()

    await s.say(ALPHA, "/update Альфа изменит срок")
    await s.bot.poll_pulls(s.time)
    await s.say(ALPHA, "/update Альфа уточнит чеклист")
    await s.say(other_topic, "решили: бета добавит проверку")
    await s.say(other_topic, "/review")
    await s.due()
    await s.say(BETA, "решили: гамма обновит отчёт")
    s.time += s.store.update_interval_seconds
    await s.bot.review(BETA)
    await s.due()
    await s.bot.poll_pulls(s.time)
    assert len(s.github.commits) == 4 and len(s.github.pulls) == 1
    assert s.github.heads["org/alpha"] == "base"
    assert not s.telegram.messages and not s.telegram.documents
    assert not editor.summary_diffs
    assert s.store.due_issue_job(s.time) is None

    branch, _ = s.github.pulls["org/alpha", 1]
    s.github.resolve_pull("org/alpha", 1, method=method)
    del s.github.branches["org/alpha", branch]
    s.time += 60
    for _ in range(5):
        await s.bot.poll_pulls(s.time)
    changed = {
        ALPHA: {"Альфа изменит срок", "Альфа уточнит чеклист"},
        other_topic: {"решили: бета добавит проверку"},
        BETA: {"решили: гамма обновит отчёт"},
    }
    all_changes = changed[ALPHA] | changed[other_topic] | changed[BETA]
    assert len(s.telegram.documents) == 3
    for room, path, diff, caption in s.telegram.documents:
        assert path == "pr-1.diff" and caption is not None
        assert "https://github.com/org/alpha/pull/1" in caption
        assert "Кратко\n" in caption and "/resend" not in caption
        assert {text for text in all_changes if text in caption} == changed[room]
        assert {text for text in all_changes if f"+{text}\n" in diff} == changed[room]
        assert diff in editor.summary_diffs
    assert len(editor.summary_diffs) == 3
    assert s.store.due_issue_job(s.time) is not None

    await s.say(ALPHA, "/update Добавь новое решение")
    await s.bot.poll_pulls(s.time)
    new_branch, pr = s.github.pulls["org/alpha", 2]
    assert pr.state == "open" and new_branch != branch
    assert s.github.parents["org/alpha", "commit-5"] == f"{method}-1"
    assert len(s.telegram.documents) == 3


async def test_operator_can_toggle_approval_and_it_applies_to_explicit_updates(
    scenario: Scenario,
) -> None:
    s = scenario
    await s.setup_chats()
    await s.say(ALPHA, "/project_approval alpha on", user_id=42)
    await s.say(PRIVATE, "/project_approval alpha on", user_id=72)
    assert "доступна оператору" in s.telegram.messages[-1][1]
    await s.say(PRIVATE, "/project_approval alpha", user_id=42)
    assert "выключено" in s.telegram.messages[-1][1]

    await s.say(PRIVATE, "/project_approval alpha on", user_id=42)
    await s.say(ALPHA, "/update Зафиксируй срок")
    [(room, filename, _, _)] = s.telegram.documents
    assert room == ALPHA
    proposal_id = filename.removesuffix(".diff")
    assert not s.github.commits

    await s.say(PRIVATE, "/project_approval alpha off", user_id=42)
    await s.say(ALPHA, f"/approve {proposal_id}")
    assert not s.github.commits
    assert "закрыто" in s.telegram.messages[-1][1]
    await s.say(ALPHA, "/update Зафиксируй срок")
    assert len(s.github.commits) == 1 and len(s.telegram.documents) == 1


async def test_restart_after_creating_ref_and_after_creating_pr(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    s.github.timeout_after_branch = True
    await s.say(ALPHA, "/update Зафиксируй срок")
    [branch] = s.github.branches
    assert not s.github.commits
    s.reopen()
    s.time += 60
    await s.due()
    assert list(s.github.branches) == [branch] and len(s.github.commits) == 1

    s.github.timeout_after_pull = True
    await s.bot.poll_pulls(s.time)
    assert len(s.github.pulls) == 1
    pull = s.store.active_pull("alpha")
    assert pull is not None and pull.number is None
    s.reopen()
    s.github.resolve_pull("org/alpha", 1, method="squash")
    s.time += 60
    await s.bot.poll_pulls(s.time)
    assert s.store.active_pull("alpha") is None
    assert len(s.github.pulls) == len(s.telegram.documents) == 1


@pytest.mark.parametrize("commit_in_merge", [False, True])
async def test_merge_while_bot_is_committing(scenario: Scenario, commit_in_merge: bool) -> None:
    s = scenario
    await s.setup_chats()
    s.bot.editor = AppendEditor()
    await s.say(ALPHA, "/update Первая правка")
    await s.bot.poll_pulls(s.time)
    if not commit_in_merge:
        s.github.before_commit = lambda: s.github.resolve_pull("org/alpha", 1, method="squash")
    s.github.timeout_after_commit = commit_in_merge
    await s.say(BETA, "/update Вторая правка")
    if commit_in_merge:
        s.github.resolve_pull("org/alpha", 1, method="squash")
        branch, _ = s.github.pulls["org/alpha", 1]
        del s.github.branches["org/alpha", branch]
    s.reopen()
    s.time += 60
    await s.bot.poll_pulls(s.time)
    await s.bot.poll_pulls(s.time)
    assert s.store.active_pull("alpha") is None
    if commit_in_merge:
        assert {(room, path) for room, path, _, _ in s.telegram.documents} == {
            (ALPHA, "pr-1.diff"),
            (BETA, "pr-1.diff"),
        }
        assert len(s.github.commits) == 2 and s.store.due_operation(s.time) is None
    else:
        assert [room for room, _, _, _ in s.telegram.documents] == [ALPHA]
        await s.due()
        await s.bot.poll_pulls(s.time)
        assert s.github.parents["org/alpha", "commit-3"] == "squash-1"
        s.github.resolve_pull("org/alpha", 2)
        s.time += 60
        await s.bot.poll_pulls(s.time)
        assert [(room, path) for room, path, _, _ in s.telegram.documents] == [
            (ALPHA, "pr-1.diff"),
            (BETA, "pr-2.diff"),
        ]


async def test_closed_pr_is_not_reported_and_next_edit_starts_fresh(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    s.bot.editor = AppendEditor()
    await s.say(ALPHA, "/update Отклонённая правка")
    await s.bot.poll_pulls(s.time)
    s.github.resolve_pull("org/alpha", 1, "closed")
    s.time += 60
    await s.bot.poll_pulls(s.time)
    assert not s.telegram.documents and s.store.due_issue_job(s.time) is None

    await s.say(BETA, "/update Другая правка")
    await s.bot.poll_pulls(s.time)
    assert s.github.parents["org/alpha", "commit-2"] == "base"
    _, pr = s.github.pulls["org/alpha", 2]
    assert pr.state == "open"


async def test_retries_diff_delivery_after_restart_and_checks_binding(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    editor = AppendEditor()
    s.bot.editor = editor
    await s.say(ALPHA, "/update Правка для альфы")
    await s.say(BETA, "/update Правка прежней привязки")
    await s.say(BETA, "/unbind", username="lead_pm")
    await s.say(BETA, "/bind alpha", username="lead_pm")
    await s.say(BETA, "/update Правка новой привязки")
    s.telegram.fail_file = "pr-1.diff"
    await s.merge()
    await s.bot.poll_pulls(s.time)
    assert not s.telegram.documents
    assert len(editor.summary_diffs) == 1
    s.reopen()
    s.telegram.fail_file = None
    s.time += 60
    for _ in range(5):
        await s.bot.poll_pulls(s.time)
    assert {room for room, _, _, _ in s.telegram.documents} == {ALPHA, BETA}
    assert len(s.telegram.documents) == 2
    [beta] = [diff for room, _, diff, _ in s.telegram.documents if room == BETA]
    assert "+Правка новой привязки" in beta and "Правка прежней привязки" not in beta
    assert len(editor.summary_diffs) == 2
    assert all("Правка прежней привязки" not in diff for diff in editor.summary_diffs)


@pytest.mark.parametrize("oversized", [False, True])
async def test_merge_notice_uses_edit_explanations_when_summary_is_unavailable(
    scenario: Scenario, monkeypatch: pytest.MonkeyPatch, oversized: bool
) -> None:
    s = scenario
    await s.setup_chats()
    s.editor.fail_summary = True
    if oversized:
        monkeypatch.setattr("pm_bot.bot.MAX_SUMMARY_DIFF_BYTES", 1)

    await s.say(ALPHA, "/update Зафиксируй срок")
    await s.merge()

    [(_, _, diff, caption)] = s.telegram.documents
    assert "+Срок — пятница." in diff
    assert caption is not None and caption.endswith("• Зафиксировали срок.")
    assert "/resend" not in caption
    assert len(s.editor.summary_diffs) == (0 if oversized else 1)
    assert s.store.due_issue_job(s.time) is not None


async def test_queued_notice_from_previous_version_gets_a_summary(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    await s.say(ALPHA, "/update Зафиксируй срок")
    s.telegram.fail_file = "pr-1.diff"
    await s.merge()
    with s.store.db:
        s.store.db.execute("ALTER TABLE pull_notices DROP COLUMN summary")
        s.store.db.execute(
            "UPDATE pull_notices SET caption = ?",
            (
                "В GitHub влит PR #1.\nhttps://github.com/org/alpha/pull/1\n"
                "Файлы из коммитов\n/resend old-operation",
            ),
        )

    s.reopen()
    s.telegram.fail_file = None
    s.time += 60
    await s.bot.poll_pulls(s.time)

    [(_, _, _, caption)] = s.telegram.documents
    assert caption is not None and "Срок — пятница." in caption
    assert "https://github.com/org/alpha/pull/1" in caption
    assert "/resend" not in caption


async def test_restart_closes_legacy_pending_and_never_writes_legacy_commit(
    scenario: Scenario,
) -> None:
    s = scenario
    await s.setup_chats(approval=True)
    proposal = await s.decision()
    op = s.store.operation(proposal)
    assert op is not None
    op.via_pull = False
    s.store.save(op)
    s.store.save(
        op.model_copy(
            update={"id": "legacy-direct", "status": "committing", "next_at": s.time, "attempts": 0}
        )
    )
    s.reopen()
    closed = s.store.operation(proposal)
    assert closed is not None and closed.status == "closed"
    assert await s.due() == "legacy-direct"
    assert not s.github.commits and not s.github.branches
