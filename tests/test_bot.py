from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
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
    OutcomeUnknown,
    Project,
    Replacement,
    Room,
    ServiceError,
)
from pm_bot.github import CommitLookup
from pm_bot.telegram import Entity, Update

ALPHA = Room(-100123450001, 12)
BETA = Room(-100123450002)
GAMMA = Room(-100123450003)
PRIVATE = Room(42)
REQUIREMENTS = "docs/requirements.md"
CHECKLIST = "docs/checklist.md"


@dataclass
class FakeTelegram:
    messages: list[tuple[Room, str]] = field(default_factory=list)
    documents: list[tuple[Room, str, str, str | None]] = field(default_factory=list)
    fail_file: str | None = None

    async def send(self, room: Room, text: str) -> None:
        self.messages.append((room, text))

    async def document(
        self,
        room: Room,
        path: str,
        content: str,
        mime: Literal["text/markdown", "text/plain"],
        *,
        caption: str | None = None,
    ) -> None:
        if path == self.fail_file:
            raise ServiceError("delivery error")
        self.documents.append((room, path, content, caption))


class FakeGitHub:
    def __init__(self) -> None:
        self.snapshots: dict[str, dict[str, dict[str, str]]] = {
            "org/alpha": {"base": {REQUIREMENTS: "# Поиск\nСрок — TBD.\n"}},
            "org/gamma": {"base": {REQUIREMENTS: "# Оплата\n"}},
        }
        self.heads = {repo: "base" for repo in self.snapshots}
        self.commits: list[tuple[str, str, str]] = []
        self.timeout_after_commit = False
        self.conflict_once = False

    async def head(self, project: Project) -> str:
        return self.heads[project.repository]

    async def read(self, project: Project, sha: str, paths: list[str]) -> dict[str, str | None]:
        snapshot = self.snapshots[project.repository][sha]
        return {path: snapshot.get(path) for path in paths}

    async def commit(
        self, project: Project, base: str, operation_id: str, changes: dict[str, str]
    ) -> str:
        repository = project.repository
        if self.conflict_once:
            self.conflict_once = False
            self.snapshots[repository]["external"] = {
                **self.snapshots[repository][base],
                "authors.md": "Правка коллеги\n",
            }
            self.heads[repository] = "external"
        if self.heads[repository] != base:
            raise Conflict("Changed branch")
        sha = f"commit-{len(self.commits) + 1}"
        self.snapshots[repository][sha] = {**self.snapshots[repository][base], **changes}
        self.commits.append((repository, operation_id, sha))
        self.heads[repository] = sha
        if self.timeout_after_commit:
            self.timeout_after_commit = False
            raise OutcomeUnknown("Response lost")
        return sha

    async def lookup(self, project: Project, base: str, operation_id: str) -> CommitLookup:
        found = next(
            (
                sha
                for repo, key, sha in self.commits
                if repo == project.repository and key == operation_id
            ),
            None,
        )
        return CommitLookup(found, True, self.heads[project.repository])


class FakeEditor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, list[str]]] = []
        self.originals: list[dict[str, str | None]] = []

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


class Scenario:
    def __init__(self, path: Path) -> None:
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
            project_operator_id=42,
            bind_admin_username="lead_pm",
            clock=lambda: self.time,
        )

    def update(
        self,
        room: Room,
        text: str,
        *,
        username: str | None = "member",
        user_id: int = 72,
        edited: int | None = None,
        reply: str | None = None,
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
        if reply is not None:
            message["reply_to_message"] = {"text": reply, "message_id": 1}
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

    async def setup_chats(self) -> None:
        for name in ("alpha", "gamma"):
            await self.say(PRIVATE, f"/project_create {name} org/{name} main", user_id=42)
            await self.say(PRIVATE, f"/project_file_add {name} {REQUIREMENTS}", user_id=42)
        await self.say(PRIVATE, f"/project_file_add alpha {CHECKLIST}", user_id=42)
        for room, project in ((ALPHA, "alpha"), (BETA, "alpha"), (GAMMA, "gamma")):
            await self.say(room, f"/bind {project}", username="Lead_PM")

    async def due(self) -> str:
        operation = self.store.due_operation(self.time)
        assert operation is not None
        await self.bot.resume(operation)
        return operation.id

    async def decision(self, room: Room = ALPHA) -> str:
        await self.say(room, "решили: срок — пятница")
        self.time += 60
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


async def test_shared_repository_independent_chat_context_and_delivery(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
    other_topic = Room(ALPHA.chat_id, 13)
    await s.say(ALPHA, "Подробность альфы")
    await s.say(other_topic, "Чужая тема")
    await s.say(GAMMA, "Подробность гаммы")
    update = await s.say(ALPHA, "/update Зафиксируй срок")
    await s.bot.handle(update)
    assert len(s.github.commits) == 1
    assert {room for room, _, _, _ in s.telegram.documents} == {ALPHA}
    assert {path for _, path, _, _ in s.telegram.documents} == {REQUIREMENTS, CHECKLIST}
    assert "Чужая тема" not in s.editor.calls[-1][2]
    await s.say(BETA, "/update Проверь срок")
    assert "пятница" in (s.editor.originals[-1][REQUIREMENTS] or "")
    assert "Подробность альфы" not in s.editor.calls[-1][2]
    await s.say(GAMMA, "/update Проверь оплату")
    assert s.editor.originals[-1] == {REQUIREMENTS: "# Оплата\n"}
    assert "Подробность гаммы" in s.editor.calls[-1][2]
    assert len(s.github.commits) == 1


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
    await s.setup_chats()
    await s.say(ALPHA, "Может, пятница?")
    s.time += 59
    assert s.store.due_room(s.time) is None
    s.time += 1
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
    await s.say(ALPHA, f"/approve {proposal}")
    await s.say(ALPHA, f"/approve {proposal}")
    assert len(s.github.commits) == 1


async def test_unbind_discards_context_and_pending_operations(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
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
    await s.setup_chats()
    first = await s.decision()
    s.github.conflict_once = True
    await s.say(ALPHA, f"/approve {first}")
    assert first == await s.due()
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
    s.telegram.fail_file = REQUIREMENTS
    await s.say(ALPHA, "/update Зафиксируй срок")
    assert len(s.github.commits) == 1
    assert not s.telegram.documents
    s.time += 10
    op_id = await s.due()
    assert [path for _, path, _, _ in s.telegram.documents] == [CHECKLIST]
    assert "/resend" in s.telegram.messages[-1][1]
    s.github.heads["org/alpha"] = "base"
    s.telegram.fail_file = None
    await s.say(BETA, f"/resend {op_id}")
    assert len(s.telegram.documents) == 1
    await s.say(ALPHA, f"/resend {op_id}")
    assert [path for _, path, _, _ in s.telegram.documents] == [CHECKLIST, REQUIREMENTS]
    assert len(s.github.commits) == 1


async def test_proposal_after_edit_needs_new_evidence(scenario: Scenario) -> None:
    s = scenario
    await s.setup_chats()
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
    assert len(s.telegram.documents) == 2
