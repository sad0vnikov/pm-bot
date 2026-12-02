import asyncio
import logging
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256
from typing import Literal, Protocol
from urllib.parse import quote

from markdown_it import MarkdownIt

from pm_bot.db import IssueJob, IssueLink, Store
from pm_bot.domain import (
    Issue,
    IssueComment,
    OutcomeUnknown,
    Project,
    Room,
    ServiceError,
    UserError,
)
from pm_bot.github import GitHubNotSent, GitHubRejected, GitHubRetry
from pm_bot.issue_model import IssueContextTooLarge, IssueEvidence, IssuePlan, IssueTask

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
LEGACY_OWNER = re.compile(
    r"(?ms)^<!-- pm-bot:issue:([a-z0-9_-]+):([0-9a-f]{64}):start -->\n"
    r".*?^<!-- pm-bot:issue:\1:\2:end -->$"
)
OWNER = re.compile(r"(?m)^<!-- pm-bot:issue:([a-z0-9_-]+):([0-9a-f]{64}):owner -->$")
INLINE_LINK = re.compile(r"\[[^\]\n]*\]\(\s*<?([^\s)>]+)>?[^)\n]*\)")
REF = re.compile(
    r"https://github\.com/([\w.-]+/[\w.-]+)/issues/([1-9][0-9]{0,17})(?![0-9])"
    r"|(?<![\w/.-])(?:([\w.-]+/[\w.-]+))?#([1-9][0-9]{0,17})(?![0-9])",
    re.IGNORECASE,
)
TASK_BOX = re.compile(r"(?m)^[ \t]*(?:[-*+] +|[0-9]+\. +)?\[([ xX])\] ")
STATUS = re.compile(
    r"(?im)(?:^[ \t]*(?:[-*+] *)?(?:status|статус)\s*[:—–-]\s*"
    r"|^[ \t]*(?:this +)?(?:task|issue|задача) +(?:is +)?"
    r"|[ \t]+[—–-][ \t]+)"
    r"\*{0,2}(completed|done|resolved|finished|cancelled|canceled|not planned|"
    r"выполнен[аоы]?|заверш[её]н[аоы]?|готов[аоы]?|сделан[аоы]?|отмен[её]н[аоы]?|отказались)"
    r"\*{0,2}[.!]?[ \t]*$"
)
CANCELLED = re.compile(r"(?i)^(?:cancelled|canceled|not planned|отмен[её]н[аоы]?|отказались)$")
MENTION = re.compile(r"(?<![\w@])@([A-Za-z0-9][A-Za-z0-9-]*(?:/[A-Za-z0-9_-]+)?)")
MARKDOWN = MarkdownIt("commonmark")


class IssueGitHub(Protocol):
    app_id: int

    async def head(self, project: Project) -> str: ...
    async def read(self, project: Project, sha: str, paths: list[str]) -> dict[str, str | None]: ...
    async def list_issues(self, project: Project) -> list[Issue]: ...
    async def get_issue(self, project: Project, number: int) -> Issue: ...
    async def create_issue(self, project: Project, title: str, body: str) -> Issue: ...
    async def update_issue(
        self,
        project: Project,
        number: int,
        *,
        state_reason: Literal["completed", "not_planned"],
    ) -> Issue: ...
    async def issue_bot_login(self, project: Project) -> str: ...
    async def list_issue_comments(self, project: Project, number: int) -> list[IssueComment]: ...
    async def create_issue_comment(
        self, project: Project, number: int, body: str
    ) -> IssueComment: ...
    async def update_issue_comment(
        self, project: Project, comment_id: int, body: str
    ) -> IssueComment: ...


class IssuePlanner(Protocol):
    async def plan(
        self, documents: dict[str, str], issues: list[Issue], links: list[IssueLink]
    ) -> IssuePlan: ...


class ObsoleteJob(Exception):
    pass


class SnapshotChanged(ServiceError):
    pass


class PublicationPending(ServiceError):
    pass


@dataclass(frozen=True)
class Snapshot:
    project: Project
    sha: str
    documents: dict[str, str]

    @cached_property
    def code_blocks(self) -> dict[str, list[tuple[int, int]]]:
        return {
            path: [
                (token.map[0], token.map[1])
                for token in MARKDOWN.parse(text)
                if token.type in {"fence", "code_block"} and token.map is not None
            ]
            for path, text in self.documents.items()
        }

    def equivalent(self, left: str, right: str) -> bool:
        prefix = f"https://github.com/{self.project.repository}/blob/"
        pattern = re.compile(re.escape(prefix) + r"[^/\s]+/")
        return pattern.sub(prefix, left) == pattern.sub(prefix, right)


@dataclass(frozen=True)
class TaskChange:
    task: IssueTask
    link: IssueLink
    sources: tuple[str, ...]

    @property
    def target(self) -> int | str:
        return self.link.issue_number or self.link.key


@dataclass(frozen=True)
class EvidenceSource:
    url: str
    lines: str


def evidence_source(snapshot: Snapshot, evidence: IssueEvidence) -> EvidenceSource | None:
    document = snapshot.documents.get(evidence.path)
    fragment = evidence.quote.replace("\r\n", "\n").replace("\r", "\n").strip()
    if document is None or not fragment:
        return None
    document = document.replace("\r\n", "\n").replace("\r", "\n")
    start = document.find(fragment)
    if start < 0 or document.find(fragment, start + 1) >= 0:
        return None

    line_start = document.rfind("\n", 0, start) + 1
    line_end = document.find("\n", start + len(fragment))
    if line_end < 0:
        line_end = len(document)
    first = document.count("\n", 0, start) + 1
    last = first + fragment.count("\n")
    if any(first <= end and last > begin for begin, end in snapshot.code_blocks[evidence.path]):
        return None
    lines = f"L{first}" + (f"-L{last}" if first != last else "")
    return EvidenceSource(
        f"https://github.com/{snapshot.project.repository}/blob/{snapshot.sha}/"
        f"{quote(evidence.path, safe='/')}#{lines}",
        document[line_start:line_end],
    )


def issue_key(evidence: list[IssueEvidence]) -> str:
    location = min((item.path, " ".join(item.quote.split()).casefold()) for item in evidence)
    return sha256("\0".join(location).encode()).hexdigest()


def explicit_numbers(
    snapshot: Snapshot, sources: list[EvidenceSource]
) -> tuple[set[int], set[int]]:
    repo = snapshot.project.repository.casefold()
    local: set[int] = set()
    foreign: set[int] = set()
    for source in sources:
        refs = INLINE_LINK.sub(r"\1", source.lines)
        for url_repo, url_number, short_repo, short_number in REF.findall(refs):
            mentioned_repo = url_repo or short_repo
            target = local if not mentioned_repo or mentioned_repo.casefold() == repo else foreign
            target.add(int(url_number or short_number))
    return local, foreign


def terminal_status(task: IssueTask, sources: list[EvidenceSource]) -> bool:
    statuses = set()
    for source in sources:
        for line in source.lines.splitlines():
            explicit = STATUS.search(line)
            if explicit and CANCELLED.fullmatch(explicit[1]):
                # A checked entry can explicitly record cancellation as its outcome.
                statuses.add("cancelled")
                continue
            if explicit:
                statuses.add("completed")
            box = TASK_BOX.match(line)
            if box:
                statuses.add("open" if box[1] == " " else "completed")
    return statuses == {task.status} or (not statuses and task.status == "open")


def normalized_title(title: str) -> str:
    return " ".join(title.casefold().split())


def prepare(
    snapshot: Snapshot, task: IssueTask, issues: dict[int, Issue], links: dict[str, IssueLink]
) -> TaskChange | None:
    if (
        not task.title.strip()
        or len(task.title.strip()) > 256
        or any(ord(char) < 32 for char in task.title)
        or not task.summary.strip()
        or len(task.summary) > 4000
        or "<!--" in task.title + task.summary
        or not task.evidence
    ):
        return None
    sources: list[EvidenceSource] = []
    for evidence in task.evidence:
        source = evidence_source(snapshot, evidence)
        if source is None:
            return None
        sources.append(source)
    if not terminal_status(task, sources):
        return None
    source_mentions = {name.casefold() for item in sources for name in MENTION.findall(item.lines)}
    if any(
        name.casefold() not in source_mentions
        for name in MENTION.findall(task.title + "\n" + task.summary)
    ):
        return None

    references, foreign = explicit_numbers(snapshot, sources)
    if len(references) > 1:
        return None
    key = issue_key(task.evidence)
    exact_link = links.get(key)
    proposed_link = links.get(task.link_key) if task.link_key is not None else None
    if task.link_key is not None and proposed_link is None:
        return None
    if exact_link and proposed_link and exact_link.key != proposed_link.key:
        return None
    link = exact_link or proposed_link
    reference = next(iter(references), None)
    if reference and reference not in issues:
        return None
    if link and reference and link.issue_number != reference:
        return None
    if task.match == "ambiguous" and (link is None or link.issue_number is not None):
        return None

    normalized = normalized_title(task.title)
    number = (link.issue_number if link else None) or reference
    if number is None and link is None:
        if task.match == "existing":
            number = task.issue_number
            if number is None or number in foreign:
                return None
        else:
            if task.issue_number is not None:
                return None
            equivalent = [
                prior for prior in links.values() if normalized_title(prior.title) == normalized
            ]
            if len(equivalent) > 1:
                return None
            if equivalent:
                link = equivalent[0]
                number = link.issue_number
            else:
                matching = [
                    issue.number
                    for issue in issues.values()
                    if normalized_title(issue.title) == normalized
                ]
                if len(matching) > 1 or (matching and matching[0] in foreign):
                    return None
                if matching:
                    number = matching[0]
    if number is not None:
        if number not in issues:
            return None
        known_links = [
            candidate for candidate in links.values() if candidate.issue_number == number
        ]
        if len(known_links) > 1:
            return None
        if known_links:
            link = known_links[0]
    elif link is None and task.status != "open":
        return None

    link = link or IssueLink(
        snapshot.project.slug, key, number, task.title.strip(), task.summary.strip(), None
    )
    return TaskChange(task, link, tuple(dict.fromkeys(source.url for source in sources)))


def marker(link: IssueLink, suffix: str) -> str:
    return f"<!-- pm-bot:issue:{link.project_slug}:{link.key}:{suffix} -->"


def document_links(sources: tuple[str, ...]) -> str:
    return "\n".join(f"- [Документ {index}]({url})" for index, url in enumerate(sources, 1))


def context_body(change: TaskChange) -> str:
    status = {
        "open": "Открыта",
        "completed": "Выполнена",
        "cancelled": "Отменена",
    }[change.task.status]
    return (
        f"### {change.task.title.strip()}\n\n"
        f"{change.task.summary.strip()}\n\n"
        f"**Статус по документам** — {status}\n\n{document_links(change.sources)}"
    )


def owner_markers(body: str) -> list[tuple[str, str]]:
    return OWNER.findall(body) + LEGACY_OWNER.findall(body)


class IssueRun:
    def __init__(self, store: Store, job: IssueJob) -> None:
        self.store = store
        self.job = job
        saved = store.issue_changes(job)
        self.created, self.updated, self.closed = (set(group) for group in saved)

    def record(
        self,
        *,
        created: int | None = None,
        updated: int | None = None,
        closed: int | None = None,
    ) -> None:
        if created is not None:
            self.created.add(created)
        if updated is not None:
            self.updated.add(updated)
        if closed is not None:
            self.closed.add(closed)
        self.store.record_issue_changes(self.job, created=created, updated=updated, closed=closed)


class IssueSync:
    def __init__(
        self,
        store: Store,
        github: IssueGitHub,
        planner: IssuePlanner,
        notify: Callable[[Room, str], Awaitable[None]],
        *,
        clock: Callable[[], int] = lambda: int(time.time()),
    ) -> None:
        self.store = store
        self.github = github
        self.planner = planner
        self.notify = notify
        self.now = clock

    async def resume(self, job: IssueJob) -> None:
        project = self.store.project(job.project_slug)
        if project is None or not self.store.issue_job_current(job):
            return
        run = IssueRun(self.store, job)
        try:
            skipped = await self.synchronize(run, project)
        except ObsoleteJob:
            await self.finish(run, project)
        except (IssueContextTooLarge, GitHubRejected, UserError) as error:
            await self.finish(run, project, problem=str(error))
        except ServiceError as error:
            now = self.now()
            rate_delay = 0
            if isinstance(error, GitHubRetry):
                rate_delay = (
                    error.retry_after if error.retry_after is not None else 60 * 2**job.attempts
                )
                self.store.record_issue_cooldown(project.repository, now + rate_delay)
            if self.store.issue_job_current(job) and job.attempts + 1 < MAX_ATTEMPTS:
                delay = max(15 * (job.attempts + 1), rate_delay)
                self.store.defer_issue_job(job, now + delay)
            else:
                await self.finish(run, project, problem=str(error))
        else:
            await self.finish(run, project, skipped=skipped)

    async def write_guard(self, job: IssueJob, snapshot: Snapshot) -> None:
        self.check_job(job, snapshot.project)
        head = await self.github.head(snapshot.project)
        self.check_job(job, snapshot.project)
        if head != snapshot.sha:
            raise SnapshotChanged("Ветка изменилась во время синхронизации GitHub Issues.")

    def check_job(self, job: IssueJob, project: Project) -> None:
        if not self.store.issue_job_current(job):
            raise ObsoleteJob
        if self.store.project(project.slug) != project:
            raise SnapshotChanged(
                "Настройки проекта изменились во время синхронизации GitHub Issues."
            )

    async def synchronize(self, run: IssueRun, project: Project) -> int:
        job = run.job
        sha = await self.github.head(project)
        originals = await self.github.read(project, sha, list(project.paths))
        documents = {path: text for path, text in originals.items() if text and text.strip()}
        self.check_job(job, project)
        if not documents:
            return 0
        snapshot = Snapshot(project, sha, documents)
        issues = {issue.number: issue for issue in await self.github.list_issues(project)}
        self.check_job(job, project)
        links = await self.recover_issue_creations(run, project, issues)
        plan = await self.planner.plan(documents, list(issues.values()), list(links.values()))
        self.check_job(job, project)

        changes = [
            change for task in plan.tasks if (change := prepare(snapshot, task, issues, links))
        ]
        targets = Counter(change.target for change in changes)
        new_titles = Counter(
            normalized_title(change.task.title)
            for change in changes
            if change.link.issue_number is None
        )
        skipped = len(plan.tasks) - len(changes)
        pending = False
        for change in changes:
            if targets[change.target] != 1 or (
                change.link.issue_number is None
                and new_titles[normalized_title(change.task.title)] != 1
            ):
                skipped += 1
                continue
            try:
                if not await self.apply(run, snapshot, change, links):
                    skipped += 1
            except PublicationPending:
                pending = True
        if pending:
            raise PublicationPending("GitHub пока не подтвердил изменение Issue или комментария.")
        return skipped

    async def authored(self, project: Project, item: Issue | IssueComment) -> bool:
        if not item.author.casefold().endswith("[bot]"):
            return False
        if item.app_id is not None:
            return item.app_id == self.github.app_id
        login = await self.github.issue_bot_login(project)
        return item.author.casefold() == login.casefold()

    async def recover_issue_creations(
        self, run: IssueRun, project: Project, issues: dict[int, Issue]
    ) -> dict[str, IssueLink]:
        job = run.job
        links = {link.key: link for link in self.store.issue_links(project.slug)}
        candidates: dict[str, list[int]] = {}
        for issue in issues.values():
            for slug, key in owner_markers(issue.body):
                if slug == project.slug and await self.authored(project, issue):
                    candidates.setdefault(key, []).append(issue.number)
        self.check_job(job, project)
        for key, numbers in candidates.items():
            previous = links.get(key)
            if previous and previous.issue_number is not None:
                continue
            if len(numbers) != 1:
                if previous is None:
                    # Reserve an ambiguous marker so it cannot produce another POST.
                    issue = issues[numbers[0]]
                    link = IssueLink(project.slug, key, None, issue.title, "", None)
                    self.store.save_issue_link(link)
                    links[key] = link
                continue
            issue = issues[numbers[0]]
            link = (
                replace(previous, issue_number=issue.number)
                if previous
                else IssueLink(project.slug, key, issue.number, issue.title, "", None)
            )
            self.store.save_issue_link(link)
            links[key] = link
            if previous:
                run.record(created=issue.number)
        return links

    async def apply(
        self, run: IssueRun, snapshot: Snapshot, change: TaskChange, links: dict[str, IssueLink]
    ) -> bool:
        job = run.job
        link = change.link
        self.check_job(job, snapshot.project)
        if link.issue_number is None:
            if link.key in links:
                raise PublicationPending
            issue = await self.create(run, snapshot, change)
            change = replace(change, link=replace(link, issue_number=issue.number))
            self.check_job(job, snapshot.project)
            await self.update_comment(run, snapshot, change, issue.number)
            return True

        issue = await self.github.get_issue(snapshot.project, link.issue_number)
        owners = owner_markers(issue.body) if await self.authored(snapshot.project, issue) else []
        if owners and owners != [(link.project_slug, link.key)]:
            return False

        self.check_job(job, snapshot.project)
        comment_error = None
        try:
            await self.update_comment(run, snapshot, change, issue.number)
        except (SnapshotChanged, GitHubRetry):
            raise
        except ServiceError as error:
            comment_error = error
        if owners and issue.state == "open" and change.task.status != "open":
            reason: Literal["completed", "not_planned"] = (
                "completed" if change.task.status == "completed" else "not_planned"
            )
            await self.close_owned(run, snapshot, issue.number, link.key, reason)
        if comment_error is not None:
            raise comment_error
        return True

    async def create(self, run: IssueRun, snapshot: Snapshot, change: TaskChange) -> Issue:
        await self.write_guard(run.job, snapshot)
        link = change.link
        self.store.save_issue_link(link)
        body = (
            f"{marker(link, 'owner')}\n"
            f"### Сведения на момент создания\n\n{link.summary}\n\n"
            f"{document_links(change.sources)}\n\n"
            "Актуальные сведения из документов бот ведёт в комментарии."
        )
        try:
            issue = await self.github.create_issue(snapshot.project, link.title, body)
        except (GitHubNotSent, GitHubRejected, GitHubRetry):
            self.store.delete_issue_link(link.project_slug, link.key)
            raise
        except OutcomeUnknown:
            raise PublicationPending from None
        self.store.save_issue_link(replace(link, issue_number=issue.number))
        run.record(created=issue.number)
        return issue

    async def close_owned(
        self,
        run: IssueRun,
        snapshot: Snapshot,
        number: int,
        key: str,
        reason: Literal["completed", "not_planned"],
    ) -> None:
        self.check_job(run.job, snapshot.project)
        current = await self.github.get_issue(snapshot.project, number)
        if (
            current.state != "open"
            or owner_markers(current.body) != [(snapshot.project.slug, key)]
            or not await self.authored(snapshot.project, current)
        ):
            return
        await self.write_guard(run.job, snapshot)
        try:
            await self.github.update_issue(snapshot.project, number, state_reason=reason)
        except OutcomeUnknown:
            latest = await self.github.get_issue(snapshot.project, number)
            if latest.state != "closed":
                raise PublicationPending from None
        run.record(closed=number)

    async def update_comment(
        self, run: IssueRun, snapshot: Snapshot, change: TaskChange, number: int
    ) -> None:
        job = run.job
        link = replace(
            change.link, title=change.task.title.strip(), summary=change.task.summary.strip()
        )
        identifier = marker(link, "comment")
        desired = f"{identifier}\n{context_body(change)}"
        comments = await self.github.list_issue_comments(snapshot.project, number)
        matches = [
            item
            for item in comments
            if item.body.split("\n", 1)[0] == identifier
            and await self.authored(snapshot.project, item)
        ]
        if len(matches) > 1:
            raise PublicationPending
        if matches:
            comment = matches[0]
            self.check_job(job, snapshot.project)
            self.store.save_issue_link(replace(link, comment_id=comment.id, comment_pending=False))
            if snapshot.equivalent(comment.body, desired):
                if link.comment_pending and number not in run.created:
                    run.record(updated=number)
                return
            await self.write_guard(job, snapshot)
            await self.github.update_issue_comment(snapshot.project, comment.id, desired)
        else:
            if link.comment_pending:
                raise PublicationPending
            await self.write_guard(job, snapshot)
            self.store.save_issue_link(replace(link, comment_id=None, comment_pending=True))
            try:
                comment = await self.github.create_issue_comment(snapshot.project, number, desired)
            except (GitHubNotSent, GitHubRejected, GitHubRetry):
                self.store.save_issue_link(replace(link, comment_pending=False))
                raise
            except OutcomeUnknown:
                raise PublicationPending from None
            self.store.save_issue_link(replace(link, comment_id=comment.id, comment_pending=False))
        if number not in run.created:
            run.record(updated=number)

    async def finish(
        self, run: IssueRun, project: Project, *, skipped: int = 0, problem: str = ""
    ) -> None:
        job = run.job
        current = self.store.issue_job_current(job)
        requester = None
        if current:
            requester = self.store.finish_issue_job(job)
        else:
            skipped, problem = 0, ""
        created, updated, closed = (
            sorted(group) for group in (run.created, run.updated, run.closed)
        )
        parts = []
        for label, numbers in (("Созданы", created), ("Обновлены", updated), ("Закрыты", closed)):
            if numbers:
                refs = ", ".join(
                    f"https://github.com/{project.repository}/issues/{number}"
                    for number in numbers[:8]
                )
                if len(numbers) > 8:
                    refs += f" и ещё {len(numbers) - 8}"
                parts.append(f"{label} {len(numbers)} — {refs}")
        if skipped:
            parts.append(f"Пропущены задачи с неоднозначной связью или основанием — {skipped}.")
        if problem:
            log.warning("Issue sync for %s: %s", project.slug, problem)
            parts.append(f"Сбой синхронизации — {problem}")
        binding = self.store.binding(job.room) if job.binding_id else None
        if parts and binding and binding.id == job.binding_id:
            await self.notify(job.room, "Синхронизация GitHub Issues\n" + "\n".join(parts))
        if requester is not None:
            summary = "\n".join(parts) if parts else "Изменений нет."
            await self.notify(
                requester, f"Синхронизация GitHub Issues для проекта {project.slug}\n{summary}"
            )


async def process_issues(sync: IssueSync) -> None:
    while True:
        job = sync.store.due_issue_job(sync.now())
        if job is None:
            await asyncio.sleep(0.5)
            continue
        await sync.resume(job)
        await asyncio.sleep(0)
