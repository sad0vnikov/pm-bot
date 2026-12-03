import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DAY = 24 * 60 * 60
DEFAULT_UPDATE_INTERVAL_MINUTES = 60
CONTEXT_MESSAGES = 30
MAX_DOCUMENT_BYTES = 64 * 1024
MAX_EDIT_BYTES = 192 * 1024


class UserError(Exception):
    """Message that may be shown in Telegram."""


class ServiceError(Exception):
    """Failure with a sanitized description."""


class Conflict(ServiceError):
    """The branch tip changed before the mutation."""


class OutcomeUnknown(ServiceError):
    """A mutation may have succeeded before the connection failed."""


@dataclass(frozen=True)
class Room:
    chat_id: int
    thread_id: int = 0


@dataclass(frozen=True)
class Project:
    slug: str
    repository: str
    branch: str
    paths: tuple[str, ...]
    issues_enabled: bool = True
    approval_required: bool = False


@dataclass(frozen=True)
class PullBatch:
    id: str
    project_slug: str
    branch: str
    base: str
    number: int | None
    state: Literal["active", "merged", "closed"]
    attempts: int


@dataclass(frozen=True)
class PullRequest:
    number: int
    state: Literal["open", "merged", "closed"]
    head: str
    merge_commit: str | None = None


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    body: str
    state: Literal["open", "closed"]
    url: str
    author: str = ""
    app_id: int | None = None


@dataclass(frozen=True)
class IssueComment:
    id: int
    body: str
    author: str
    app_id: int | None = None


@dataclass(frozen=True)
class Binding:
    id: str
    room: Room
    project: Project


@dataclass(frozen=True)
class Note:
    message_id: int
    text: str
    version: int
    date: int
    queued_at: int | None
    author_id: int | None


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["ignore", "clarify", "change"]
    explanation: str
    paths: list[str]
    source_ids: list[int]


class Replacement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    before: str
    after: str


class FileEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    new_file: str | None
    replacements: list[Replacement]


class EditPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    explanation: str
    files: list[FileEdit]


class ReviewPart(BaseModel):
    ids: list[int]
    context_limit: int = CONTEXT_MESSAGES
    previous_id: int | None = None
    attempts: int = 0
    ready_at: int = 0


class ReviewWork(BaseModel):
    binding_id: str
    manual: bool
    parts: list[ReviewPart]
    made_proposal: bool = False
    had_proposal: bool = False
    too_large: int = 0
    problem: str = ""


class Operation(BaseModel):
    id: str
    chat_id: int
    thread_id: int
    binding_id: str
    created_at: int
    kind: Literal["explicit", "proactive"]
    status: Literal["pending", "committing", "replan", "staged", "committed", "closed", "uncertain"]
    next_at: int | None = None
    base: str
    explanation: str
    paths: list[str]
    changes: dict[str, str] = Field(default_factory=dict)
    hashes: dict[str, str] = Field(default_factory=dict)
    sources: dict[int, int] = Field(default_factory=dict)
    trigger_ids: list[int] = Field(default_factory=list)
    commit: str | None = None
    sent: list[str] = Field(default_factory=list)
    attempts: int = 0
    revisions: int = 0
    via_pull: bool = False
    approval_required: bool = False
    pull_id: str | None = None
    originals: dict[str, str | None] = Field(default_factory=dict)
    failures: int = 0

    @property
    def room(self) -> Room:
        return Room(self.chat_id, self.thread_id)


def validate_path(path: str) -> str:
    if (
        not path.endswith(".md")
        or len(path.encode("utf-8")) > 240
        or re.search(r"[\\:\x00-\x1f\x7f]", path)
        or any(part in {"", ".", "..", ".git", ".github"} for part in path.casefold().split("/"))
    ):
        raise UserError("Укажите относительный путь к Markdown-файлу проекта.")
    return path


def apply_edits(plan: EditPlan, originals: dict[str, str | None]) -> dict[str, str]:
    changes: dict[str, str] = {}
    seen: set[str] = set()
    for edit in plan.files:
        path = validate_path(edit.path)
        if path not in originals or path in seen:
            raise UserError("В плане правки есть файл вне выбранного списка или повтор пути.")
        seen.add(path)
        original = originals[path]
        if original in (None, "") and edit.new_file is not None:
            if not edit.new_file or not edit.new_file.strip() or edit.replacements:
                raise UserError("Для нового файла нужен полный текст Markdown.")
            updated = edit.new_file
        else:
            if original is None:
                raise UserError("Для нового файла нужен полный текст Markdown.")
            if edit.new_file is not None:
                raise UserError("Для существующего файла нужны точечные замены.")
            ranges: list[tuple[int, int, str]] = []
            for replacement in edit.replacements:
                start = original.find(replacement.before)
                if (
                    not replacement.before
                    or start < 0
                    or original.find(replacement.before, start + 1) >= 0
                ):
                    raise UserError("Фрагмент для правки не найден однозначно.")
                ranges.append((start, start + len(replacement.before), replacement.after))

            updated = original
            right = len(original)
            for start, end, after in sorted(ranges, reverse=True):
                if end > right:
                    raise UserError("Фрагменты правки пересекаются.")
                updated = updated[:start] + after + updated[end:]
                right = start
            if original.strip() and not updated.strip():
                raise UserError("Правка оставила бы документ без содержимого.")
        if "\x00" in updated or len(updated.encode("utf-8")) > MAX_DOCUMENT_BYTES:
            raise UserError("Документ превышает допустимый размер или содержит двоичные данные.")
        if updated != original:
            changes[path] = updated

    if sum(len(text.encode("utf-8")) for text in changes.values()) > MAX_EDIT_BYTES:
        raise UserError("Изменения слишком объёмные. Разделите запрос на несколько правок.")
    return changes
