import logging
from dataclasses import replace
from difflib import unified_diff
from typing import Protocol

from pm_bot.db import PullNotice, Store
from pm_bot.domain import (
    Conflict,
    Operation,
    Project,
    PullBatch,
    PullRequest,
    Room,
    ServiceError,
    UserError,
)
from pm_bot.github import CommitLookup, GitHubRetry

log = logging.getLogger(__name__)
POLL_INTERVAL = 60
MAX_NOTICE_BYTES = 4 * 1024 * 1024


class PullGitHub(Protocol):
    async def head(self, project: Project) -> str: ...
    async def branch_head(self, project: Project) -> str | None: ...
    async def create_branch(self, project: Project, base: str) -> None: ...
    async def read(self, project: Project, sha: str, paths: list[str]) -> dict[str, str | None]: ...
    async def commit(
        self, project: Project, base: str, operation_id: str, changes: dict[str, str]
    ) -> str: ...
    async def lookup(self, project: Project, base: str, operation_id: str) -> CommitLookup: ...
    async def find_pull(self, project: Project, branch: str) -> PullRequest | None: ...
    async def get_pull(self, project: Project, number: int, branch: str) -> PullRequest: ...
    async def create_pull(self, project: Project, branch: str) -> PullRequest: ...
    async def pull_commits(self, project: Project, number: int) -> dict[str, str]: ...
    async def includes_commit(self, project: Project, commit: str, tip: str) -> bool: ...


def retry_delay(attempts: int, error: ServiceError | UserError) -> int:
    delay = min(POLL_INTERVAL * (1 << min(attempts, 4)), 900)
    if isinstance(error, GitHubRetry):
        return max(delay, error.retry_after or 0)
    return delay


def document_diff(op: Operation, paths: set[str]) -> str:
    sections: list[str] = []
    for path, content in op.changes.items():
        if path not in paths:
            continue
        original = op.originals[path]
        lines = unified_diff(
            (original or "").splitlines(keepends=True),
            content.splitlines(keepends=True),
            fromfile=path if original is not None else "/dev/null",
            tofile=path,
            n=0,
        )
        sections.extend(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in lines
        )
    return "".join(sections)


def pull_notices(
    project: Project, pull: PullBatch, number: int, operations: list[Operation]
) -> list[PullNotice]:
    diffs: dict[tuple[Room, str], list[tuple[str, set[str], str]]] = {}
    allowed = set(project.paths)
    for op in operations:
        paths = allowed.intersection(op.paths)
        diff = document_diff(op, paths)
        if diff:
            explanation = op.explanation.strip() if paths.issuperset(op.paths) else ""
            diffs.setdefault((op.room, op.binding_id), []).append((diff, paths, explanation))
    url = f"https://github.com/{project.repository}/pull/{number}"
    notices = []
    for (room, binding_id), patches in diffs.items():
        groups: list[list[tuple[str, set[str], str]]] = [[]]
        size = 0
        for patch, paths, explanation in patches:
            weight = len(patch.encode())
            if size + weight > MAX_NOTICE_BYTES and groups[-1]:
                groups.append([])
                size = 0
            groups[-1].append((patch, paths, explanation))
            size += weight
        for part, group in enumerate(groups, 1):
            suffix = f"-{part}" if len(groups) > 1 else ""
            caption = f"Документация обновлена в PR #{number}."
            if suffix:
                caption += f" Часть {part} из {len(groups)}."
            explanations = dict.fromkeys(explanation for _, _, explanation in group if explanation)
            fallback = "\n".join(f"• {explanation}" for explanation in explanations)
            notices.append(
                PullNotice(
                    pull.id,
                    binding_id,
                    room,
                    part,
                    f"pr-{number}{suffix}.diff",
                    "\n".join(patch for patch, _, _ in group),
                    f"{caption}\n{url}\n\n{fallback}",
                    tuple(sorted(set().union(*(paths for _, paths, _ in group)))),
                )
            )
    return notices


class Pulls:
    def __init__(self, store: Store, github: PullGitHub) -> None:
        self.store = store
        self.github = github

    async def snapshot(self, project: Project, now: int) -> str:
        pull = await self.active(project, now)
        if pull is not None:
            branch = await self.github.branch_head(replace(project, branch=pull.branch))
            if branch is not None:
                return branch
            if pull.number is not None:
                raise ServiceError("GitHub: ветка открытого PR недоступна.")
        return await self.github.head(project)

    async def active(self, project: Project, now: int) -> PullBatch | None:
        pull = self.store.active_pull(project.slug)
        if pull is not None and (
            pull.number is not None
            or any(op.status == "staged" for op in self.store.pull_operations(pull.id))
        ):
            await self.refresh(project, pull, now)
            return self.store.active_pull(project.slug)
        return pull

    async def publish(self, op: Operation, project: Project, now: int) -> None:
        pull = await self.active(project, now)
        if op.pull_id is not None:
            current = self.store.operation(op.id)
            if current is None or current.status != "committing":
                return
            op = current
        if pull is None:
            pull = self.store.start_pull(project.slug, await self.github.head(project), now)
        branch = replace(project, branch=pull.branch)
        head = await self.github.branch_head(branch)
        if head is None and pull.number is None:
            await self.github.create_branch(branch, pull.base)
            head = pull.base
        if head is None:
            raise ServiceError("GitHub: ветка открытого PR недоступна.")

        if op.pull_id == pull.id and op.attempts:
            lookup = await self.github.lookup(branch, op.base, op.id)
            if lookup.commit:
                if await self.github.read(project, lookup.commit, op.paths) != op.changes:
                    raise ServiceError(
                        "GitHub: содержимое найденного коммита не совпадает с правкой."
                    )
                self.stage(op, pull, lookup.commit, now)
                return
            if not lookup.base_reached:
                raise ServiceError("GitHub: не удалось подтвердить предыдущую попытку записи.")
            head = lookup.head

        if head != op.base:
            latest = await self.github.read(project, head, op.paths)
            if latest == op.changes:
                op.status, op.next_at = "closed", None
                op.changes, op.originals = {}, {}
                self.store.save(op)
                return
            if latest != op.originals:
                raise Conflict("Ветка GitHub изменилась.")
            op.base = head

        op.pull_id = pull.id
        op.attempts += 1
        op.next_at = now + min(10 * op.attempts, 60)
        self.store.save(op)
        try:
            sha = await self.github.commit(branch, op.base, op.id, op.changes)
        except Conflict:
            # Recheck the PR and the branch before trying the change again.
            op.next_at = now
            self.store.save(op)
        else:
            self.stage(op, pull, sha, now)

    def stage(self, op: Operation, pull: PullBatch, sha: str, now: int) -> None:
        op.status, op.commit, op.next_at = "staged", sha, None
        self.store.stage_pull_operation(op, pull, now)

    async def poll(self, pull: PullBatch, now: int) -> None:
        project = self.store.project(pull.project_slug)
        if project is None:
            return
        try:
            await self.refresh(project, pull, now)
        except (ServiceError, UserError) as error:
            if pull.attempts == 0:
                log.warning("Pull request check for %s: %s", pull.project_slug, error)
            self.store.defer_pull(
                pull.id, now + retry_delay(pull.attempts, error), attempts=pull.attempts + 1
            )

    async def refresh(self, project: Project, pull: PullBatch, now: int) -> None:
        if pull.number is None:
            ops = self.store.pull_operations(pull.id)
            if not any(op.status == "staged" for op in ops):
                self.store.defer_pull(pull.id, now + POLL_INTERVAL)
                return
            remote = await self.github.find_pull(project, pull.branch)
            if remote is None:
                remote = await self.github.create_pull(project, pull.branch)
        else:
            remote = await self.github.get_pull(project, pull.number, pull.branch)
        if remote.state == "open":
            self.store.defer_pull(pull.id, now + POLL_INTERVAL, number=remote.number)
        else:
            await self.finish(project, pull, remote, now)

    async def finish(
        self, project: Project, pull: PullBatch, remote: PullRequest, now: int
    ) -> None:
        operations = self.store.pull_operations(pull.id)
        included = []
        notices = []
        if remote.state == "merged":
            if remote.merge_commit is None:
                raise ServiceError("GitHub: результат слияния пока недоступен.")
            commits = await self.github.pull_commits(project, remote.number)
            markers = {
                line.removeprefix("PM-Bot-Operation: "): sha
                for sha, message in commits.items()
                for line in message.splitlines()
                if line.startswith("PM-Bot-Operation: ")
            }
            for op in operations:
                if op.status not in {"staged", "committing"}:
                    continue
                sha = op.commit or markers.get(op.id)
                if sha is not None and (
                    sha in commits
                    or await self.github.includes_commit(project, sha, remote.merge_commit)
                ):
                    if op.commit is None and await self.github.read(project, sha, op.paths) != (
                        op.changes
                    ):
                        raise ServiceError("GitHub: сохранённая правка отличается от коммита в PR.")
                    op.status, op.commit, op.next_at = "committed", sha, None
                    included.append(op)
                elif sha is None or (
                    sha != remote.head
                    and await self.github.includes_commit(project, remote.head, sha)
                ):
                    op.status, op.commit, op.next_at = "committing", None, now
                    op.pull_id, op.attempts = None, 0
                else:
                    op.status, op.next_at = "closed", None
            order = {sha: index for index, sha in enumerate(commits)}
            included.sort(key=lambda op: order.get(op.commit or "", -1))
            notices = pull_notices(project, pull, remote.number, included)
        else:
            for op in operations:
                if op.status in {"staged", "committing"}:
                    op.status, op.next_at = "closed", None
        for op in operations:
            if op.status in {"closed", "committed"}:
                op.changes, op.originals = {}, {}
        self.store.finish_pull(
            pull,
            remote.number,
            "merged" if remote.state == "merged" else "closed",
            operations,
            notices,
            now,
        )
