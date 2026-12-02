import asyncio
import logging
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Literal, Protocol
from urllib.parse import quote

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
BLOCK = re.compile(
    r"(?ms)^<!-- pm-bot:issue:([a-z0-9_-]+):([0-9a-f]{64}):start -->\n"
    r".*?^<!-- pm-bot:issue:\1:\2:end -->$"
)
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
FENCE = re.compile(r"(?m)^[ \t]{0,3}(`{3,}|~{3,})")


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
        body: str | None = None,
        state_reason: Literal["completed", "not_planned"] | None = None,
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
    fragment = evidence.quote.strip()
    if document is None or not fragment:
        return None
    start = document.find(fragment)
    if start < 0 or document.find(fragment, start + 1) >= 0:
        return None

    line_start = document.rfind("\n", 0, start) + 1
    line_end = document.find("\n", start + len(fragment))
    if line_end < 0:
        line_end = len(document)
    fence = ""
    for match in FENCE.finditer(document, 0, line_end):
        if match.start() >= line_start:
            return None
        fence_marks = match[1]
        if not fence:
            fence = fence_marks
        elif fence[0] == fence_marks[0] and len(fence_marks) >= len(fence):
            fence = ""
    if fence:
        return None
    first = document.count("\n", 0, start) + 1
    last = first + fragment.count("\n")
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


def context_body(change: TaskChange) -> str:
    links = "\n".join(f"- [Документ {index}]({url})" for index, url in enumerate(change.sources, 1))
    status = {
        "open": "Открыта",
        "completed": "Выполнена",
        "cancelled": "Отменена",
    }[change.task.status]
    return (
        f"### {change.task.title.strip()}\n\n"
        f"{change.task.summary.strip()}\n\n"
        f"**Статус по документам** — {status}\n\n{links}"
    )


def managed_block(link: IssueLink, context: str) -> str:
    return f"{marker(link, 'start')}\n{context}\n{marker(link, 'end')}"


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
            if self.store.issue_job_current(job) and job.attempts + 1 < MAX_ATTEMPTS:
                delay = 15 * (job.attempts + 1)
                if isinstance(error, GitHubRetry) and error.retry_after is not None:
                    delay = max(delay, error.retry_after)
                self.store.defer_issue_job(job, self.now() + delay)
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
            raise PublicationPending("GitHub пока не подтвердил создание Issue или комментария.")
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
            for block in BLOCK.finditer(issue.body):
                slug, key = block.groups()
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
        if link.issue_number is None:
            if link.key in links:
                raise PublicationPending
            await self.create(run, snapshot, change)
            return True

        await self.write_guard(job, snapshot)
        issue = await self.github.get_issue(snapshot.project, link.issue_number)
        self.check_job(job, snapshot.project)
        owned_blocks = (
            list(BLOCK.finditer(issue.body)) if await self.authored(snapshot.project, issue) else []
        )
        if owned_blocks:
            if len(owned_blocks) != 1 or owned_blocks[0].groups() != (link.project_slug, link.key):
                return False
            await self.update_owned(run, snapshot, change, issue, owned_blocks[0])
        else:
            await self.update_comment(run, snapshot, change, issue)
        return True

    async def create(self, run: IssueRun, snapshot: Snapshot, change: TaskChange) -> None:
        job = run.job
        await self.write_guard(job, snapshot)
        link = change.link
        self.store.save_issue_link(link)
        try:
            issue = await self.github.create_issue(
                snapshot.project, link.title, managed_block(link, context_body(change))
            )
        except (GitHubNotSent, GitHubRejected, GitHubRetry):
            self.store.delete_issue_link(link.project_slug, link.key)
            raise
        except OutcomeUnknown:
            raise PublicationPending from None
        self.store.save_issue_link(replace(link, issue_number=issue.number))
        run.record(created=issue.number)

    async def update_owned(
        self,
        run: IssueRun,
        snapshot: Snapshot,
        change: TaskChange,
        issue: Issue,
        block: re.Match[str],
    ) -> None:
        job = run.job
        desired = managed_block(change.link, context_body(change))
        body = None
        if not snapshot.equivalent(block[0], desired):
            body = issue.body[: block.start()] + desired + issue.body[block.end() :]
        reason: Literal["completed", "not_planned"] | None = None
        if issue.state == "open" and change.task.status != "open":
            reason = "completed" if change.task.status == "completed" else "not_planned"
        if body is None and reason is None:
            return
        self.check_job(job, snapshot.project)
        try:
            await self.github.update_issue(
                snapshot.project, issue.number, body=body, state_reason=reason
            )
        except OutcomeUnknown:
            latest = await self.github.get_issue(snapshot.project, issue.number)
            if (body is not None and desired not in latest.body) or (
                reason is not None and latest.state != "closed"
            ):
                raise PublicationPending from None
        self.store.save_issue_link(
            replace(
                change.link, title=change.task.title.strip(), summary=change.task.summary.strip()
            )
        )
        if body is not None:
            run.record(updated=issue.number)
        if reason is not None:
            run.record(closed=issue.number)

    async def update_comment(
        self, run: IssueRun, snapshot: Snapshot, change: TaskChange, issue: Issue
    ) -> None:
        job = run.job
        link = replace(
            change.link, title=change.task.title.strip(), summary=change.task.summary.strip()
        )
        identifier = marker(link, "comment")
        desired = f"{identifier}\n{context_body(change)}"
        comments = await self.github.list_issue_comments(snapshot.project, issue.number)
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
                if link.comment_pending:
                    run.record(updated=issue.number)
                return
            await self.write_guard(job, snapshot)
            await self.github.update_issue_comment(snapshot.project, comment.id, desired)
        else:
            if link.comment_pending:
                raise PublicationPending
            await self.write_guard(job, snapshot)
            self.store.save_issue_link(replace(link, comment_id=None, comment_pending=True))
            try:
                comment = await self.github.create_issue_comment(
                    snapshot.project, issue.number, desired
                )
            except (GitHubNotSent, GitHubRejected, GitHubRetry):
                self.store.save_issue_link(replace(link, comment_pending=False))
                raise
            except OutcomeUnknown:
                raise PublicationPending from None
            self.store.save_issue_link(replace(link, comment_id=comment.id, comment_pending=False))
        run.record(updated=issue.number)

    async def finish(
        self, run: IssueRun, project: Project, *, skipped: int = 0, problem: str = ""
    ) -> None:
        job = run.job
        current = self.store.issue_job_current(job)
        if current:
            self.store.finish_issue_job(job)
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
        binding = self.store.binding(job.room)
        if parts and binding and binding.id == job.binding_id:
            await self.notify(job.room, "Синхронизация GitHub Issues\n" + "\n".join(parts))


async def process_issues(sync: IssueSync) -> None:
    while True:
        job = sync.store.due_issue_job(sync.now())
        if job is None:
            await asyncio.sleep(0.5)
            continue
        await sync.resume(job)
        await asyncio.sleep(0)
