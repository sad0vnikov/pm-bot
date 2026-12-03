import base64
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast
from urllib.parse import quote

import httpx
import jwt

from pm_bot.domain import (
    MAX_DOCUMENT_BYTES,
    Conflict,
    Issue,
    IssueComment,
    OutcomeUnknown,
    Project,
    PullRequest,
    ServiceError,
    UserError,
)

MUTATION = """
mutation($input: CreateCommitOnBranchInput!) {
  createCommitOnBranch(input: $input) { commit { oid } }
}
"""

SUB_ISSUE_PARENT = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) { id issue(number: $number) { id } }
}
"""

CREATE_SUB_ISSUE = """
mutation($input: CreateIssueInput!) {
  createIssue(input: $input) { issue { number parent { id } } }
}
"""

PULL_COMMITS = """
query($owner: String!, $repo: String!, $number: Int!, $after: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      commits(first: 100, after: $after) {
        nodes { commit { oid message } }
        pageInfo { hasNextPage endCursor }
      }
    }
  }
}
"""

TokenScope = Literal["contents", "issues", "pull_requests"]
CloseReason = Literal["completed", "not_planned"]
WriteKind = Literal["commit", "issue", "pull"]


@dataclass(frozen=True)
class CommitLookup:
    commit: str | None
    base_reached: bool
    head: str


@dataclass(frozen=True)
class AccessToken:
    value: str
    expires_at: float


class GitHubRetry(ServiceError):
    def __init__(self, retry_after: int | None) -> None:
        super().__init__("GitHub: превышен лимит запросов.")
        self.retry_after = retry_after


class GitHubRejected(ServiceError):
    def __init__(self, status_code: int | None, message: str | None = None) -> None:
        super().__init__(message or f"GitHub: HTTP {status_code}.")
        self.status_code = status_code


class GitHubNotSent(ServiceError):
    """An issue mutation failed before its request was sent."""


def _rate_limited(response: httpx.Response) -> bool:
    if response.status_code == 429:
        return True
    if response.status_code != 403:
        return False
    if "retry-after" in response.headers or response.headers.get("x-ratelimit-remaining") == "0":
        return True
    try:
        data = response.json()
    except ValueError:
        return False
    message = str(data.get("message", "")).casefold() if isinstance(data, dict) else ""
    return "secondary rate limit" in message or "api rate limit exceeded" in message


def _retry_after(response: httpx.Response) -> int | None:
    retry_after = response.headers.get("retry-after", "")
    if re.fullmatch(r"[0-9]{1,10}", retry_after):
        return int(retry_after)
    if response.headers.get("x-ratelimit-remaining") == "0":
        reset = response.headers.get("x-ratelimit-reset", "")
        if re.fullmatch(r"[0-9]{1,12}", reset):
            return max(1, int(reset) - int(time.time()) + 1)
    return None


def _issue_identity(data: dict[str, Any]) -> tuple[str, int | None]:
    user = data.get("user")
    login = user.get("login") if isinstance(user, dict) else None
    app = data.get("performed_via_github_app")
    app_id = app.get("id") if isinstance(app, dict) else None
    return login if isinstance(login, str) else "", app_id if type(app_id) is int else None


def _issue_body(data: dict[str, Any]) -> str:
    body = data["body"]
    if body is None:
        return ""
    if isinstance(body, str):
        return body
    raise ValueError("Invalid issue body")


def _parse_issue(data: dict[str, Any]) -> Issue:
    if "pull_request" in data:
        raise GitHubRejected(404)
    number, title, state, url = (data[key] for key in ("number", "title", "state", "html_url"))
    if (
        type(number) is not int
        or number < 1
        or not isinstance(title, str)
        or state not in {"open", "closed"}
        or not isinstance(url, str)
        or not url
    ):
        raise ValueError("Invalid issue")
    author, app_id = _issue_identity(data)
    return Issue(number, title, _issue_body(data), state, url, author, app_id)


def _parse_issue_comment(data: dict[str, Any]) -> IssueComment:
    comment_id = data["id"]
    if type(comment_id) is not int or comment_id < 1:
        raise ValueError("Invalid issue comment")
    author, app_id = _issue_identity(data)
    return IssueComment(comment_id, _issue_body(data), author, app_id)


def _unexpected_response(*, mutation: bool) -> ServiceError:
    error = OutcomeUnknown if mutation else ServiceError
    return error("GitHub: неожиданный ответ API.")


def _read_sha(data: object) -> str:
    sha = data.get("sha") if isinstance(data, dict) else None
    if not isinstance(sha, str) or not sha:
        raise _unexpected_response(mutation=False)
    return sha


def _parse_pull(data: dict[str, Any], project: Project, branch: str) -> PullRequest:
    number, state = data["number"], data["state"]
    if type(number) is not int or number < 1 or state not in {"open", "closed"}:
        raise ValueError("Invalid pull request")
    head, base = data["head"], data["base"]
    if (
        head["ref"] != branch
        or base["ref"] != project.branch
        or str(head["repo"]["full_name"]).casefold() != project.repository.casefold()
        or str(base["repo"]["full_name"]).casefold() != project.repository.casefold()
    ):
        raise ServiceError("GitHub: ветки PR отличаются от настроек проекта.")
    merged = bool(data.get("merged") or data.get("merged_at"))
    merge_commit = data.get("merge_commit_sha") if merged else None
    if merged and (not isinstance(merge_commit, str) or not merge_commit):
        raise ValueError("Missing merge commit")
    return PullRequest(number, "merged" if merged else state, _read_sha(head), merge_commit)


def repository_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", value):
        raise UserError("Укажите репозиторий в формате owner/repo.")
    if value.split("/")[1] in {".", ".."}:
        raise UserError("Укажите репозиторий в формате owner/repo.")
    return value


def branch_name(branch: str) -> str:
    if (
        branch == "@"
        or branch.startswith("-")
        or branch.endswith(".")
        or ".." in branch
        or "@{" in branch
        or re.search(r"[\x00-\x20\x7f~^:?*\[\\]", branch)
        or any(
            not part or part.startswith(".") or part.endswith(".lock") for part in branch.split("/")
        )
    ):
        raise UserError("Укажите допустимое имя существующей ветки GitHub.")
    return branch


class GitHub:
    def __init__(self, client: httpx.AsyncClient, app_id: int, private_key: bytes) -> None:
        self.client = client
        self.app_id = app_id
        self.private_key = private_key
        self.tokens: dict[tuple[str, TokenScope], AccessToken] = {}
        self._issue_bot_login: str | None = None

    async def _send(
        self, method: str, route: str, token: str, *, write: WriteKind | None = None, **kwargs: Any
    ) -> httpx.Response:
        try:
            response = await self.client.request(
                method,
                f"https://api.github.com{route}",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/vnd.github+json",
                },
                **kwargs,
            )
        except httpx.RequestError as failure:
            if write == "issue" and isinstance(
                failure, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
            ):
                raise GitHubNotSent("GitHub: не удалось установить соединение.") from None
            error = OutcomeUnknown if write is not None else ServiceError
            raise error("GitHub: соединение прервалось.") from None
        if not response.is_success:
            if _rate_limited(response):
                raise GitHubRetry(_retry_after(response))
            if response.is_client_error:
                raise GitHubRejected(response.status_code)
            error = OutcomeUnknown if write and response.status_code >= 500 else ServiceError
            raise error(f"GitHub: HTTP {response.status_code}.")
        return response

    async def _request(
        self, method: str, route: str, token: str, *, write: WriteKind | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        response = await self._send(method, route, token, write=write, **kwargs)
        try:
            parsed = response.json()
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
        raise _unexpected_response(mutation=write is not None)

    def _app_bearer(self, now: float) -> str:
        try:
            return jwt.encode(
                {"iat": int(now) - 60, "exp": int(now) + 540, "iss": str(self.app_id)},
                self.private_key,
                algorithm="RS256",
            )
        except (jwt.PyJWTError, ValueError):
            raise ServiceError("GitHub: проверьте приватный ключ приложения.") from None

    async def _token(self, repository: str, scope: TokenScope = "contents") -> str:
        key = (repository.casefold(), scope)
        now = time.time()
        cached = self.tokens.get(key)
        if cached and cached.expires_at > now:
            return cached.value
        bearer = self._app_bearer(now)
        installation = await self._request("GET", f"/repos/{repository}/installation", bearer)
        installation_id = installation.get("id")
        if type(installation_id) is not int or installation_id < 1:
            raise _unexpected_response(mutation=False)
        permissions = {scope: "write"}
        if scope == "pull_requests":
            permissions["contents"] = "read"
        token = await self._request(
            "POST",
            f"/app/installations/{installation_id}/access_tokens",
            bearer,
            json={"repositories": [repository.split("/")[1]], "permissions": permissions},
        )
        value = token.get("token")
        if not isinstance(value, str) or not value:
            raise _unexpected_response(mutation=False)
        self.tokens[key] = AccessToken(value, now + 50 * 60)
        return value

    async def _get(self, project: Project, path: str) -> dict[str, Any]:
        token = await self._token(project.repository)
        return await self._request("GET", f"/repos/{project.repository}{path}", token)

    async def head(self, project: Project) -> str:
        data = await self._get(project, f"/git/ref/heads/{quote(project.branch, safe='/')}")
        return _read_sha(data.get("object"))

    async def branch_head(self, project: Project) -> str | None:
        try:
            return await self.head(project)
        except GitHubRejected as error:
            if error.status_code != 404:
                raise
            return None

    async def create_branch(self, project: Project, base: str) -> None:
        await self._request(
            "POST",
            f"/repos/{project.repository}/git/refs",
            await self._token(project.repository),
            write="pull",
            json={"ref": f"refs/heads/{project.branch}", "sha": base},
        )

    async def find_pull(self, project: Project, branch: str) -> PullRequest | None:
        def find(row: dict[str, Any]) -> int:
            number = row["number"]
            if type(number) is not int or number < 1:
                raise ValueError("Invalid pull request number")
            return number

        numbers = await self._pages(
            project,
            "/pulls",
            find,
            query={
                "state": "all",
                "head": f"{project.repository.split('/')[0]}:{branch}",
            },
            scope="pull_requests",
        )
        if len(numbers) > 1:
            raise ServiceError("GitHub: для служебной ветки найдено несколько PR.")
        return await self.get_pull(project, numbers[0], branch) if numbers else None

    async def get_pull(self, project: Project, number: int, branch: str) -> PullRequest:
        data = await self._request(
            "GET",
            f"/repos/{project.repository}/pulls/{number}",
            await self._token(project.repository, "pull_requests"),
        )
        try:
            return _parse_pull(data, project, branch)
        except (KeyError, TypeError, ValueError):
            raise _unexpected_response(mutation=False) from None

    async def create_pull(self, project: Project, branch: str) -> PullRequest:
        data = await self._request(
            "POST",
            f"/repos/{project.repository}/pulls",
            await self._token(project.repository, "pull_requests"),
            write="pull",
            json={
                "base": project.branch,
                "head": branch,
                "title": f"Update project documents ({project.slug})",
            },
        )
        try:
            return _parse_pull(data, project, branch)
        except (KeyError, TypeError, ValueError):
            raise _unexpected_response(mutation=True) from None

    async def pull_commits(self, project: Project, number: int) -> dict[str, str]:
        owner, repo = project.repository.split("/")
        token = await self._token(project.repository, "pull_requests")
        after = None
        commits: dict[str, str] = {}
        while True:
            data = await self._request(
                "POST",
                "/graphql",
                token,
                json={
                    "query": PULL_COMMITS,
                    "variables": {"owner": owner, "repo": repo, "number": number, "after": after},
                },
            )
            try:
                if data.get("errors"):
                    raise ValueError("Incomplete pull request")
                page = data["data"]["repository"]["pullRequest"]["commits"]
                for node in page["nodes"]:
                    commit = node["commit"]
                    sha, message = commit["oid"], commit["message"]
                    if not isinstance(sha, str) or not isinstance(message, str):
                        raise ValueError("Invalid commit")
                    commits[sha] = message
                info = page["pageInfo"]
                if not info["hasNextPage"]:
                    return commits
                cursor = info["endCursor"]
                if not isinstance(cursor, str) or not cursor or cursor == after:
                    raise ValueError("Invalid next cursor")
                after = cursor
            except (KeyError, TypeError, ValueError):
                raise _unexpected_response(mutation=False) from None

    async def includes_commit(self, project: Project, commit: str, tip: str) -> bool:
        if commit == tip:
            return True
        data = await self._get(project, f"/compare/{commit}...{tip}?per_page=1")
        status = data.get("status")
        if status not in {"ahead", "behind", "identical", "diverged"}:
            raise _unexpected_response(mutation=False)
        return status in {"ahead", "identical"}

    async def read(self, project: Project, sha: str, paths: list[str]) -> dict[str, str | None]:
        commit = await self._get(project, f"/git/commits/{sha}")
        root = _read_sha(commit.get("tree"))
        trees: dict[str, dict[str, Any]] = {}
        result: dict[str, str | None] = {}
        for path in paths:
            blob = await self._file_entry(project, root, path, trees)
            if blob is None:
                result[path] = None
                continue
            size = blob.get("size")
            if type(size) is not int or size < 0:
                raise _unexpected_response(mutation=False)
            if size > MAX_DOCUMENT_BYTES:
                raise UserError(f"Файл {path} превышает 64 КиБ.")
            blob_sha = _read_sha(blob)
            raw = await self._get(project, f"/git/blobs/{blob_sha}")
            encoding, content = raw.get("encoding"), raw.get("content")
            if not isinstance(encoding, str) or not isinstance(content, str):
                raise _unexpected_response(mutation=False)
            try:
                if encoding != "base64":
                    raise ValueError("unexpected encoding")
                contents = base64.b64decode("".join(content.split()), validate=True).decode()
            except (UnicodeError, ValueError):
                raise UserError(f"Сохраните {path} в UTF-8.") from None
            if "\x00" in contents:
                raise UserError(f"Файл {path} содержит двоичные данные.")
            result[path] = contents
        return result

    async def _file_entry(
        self, project: Project, tree: str, path: str, cache: dict[str, dict[str, Any]]
    ) -> dict[str, Any] | None:
        parts = path.split("/")
        for index, name in enumerate(parts):
            if tree not in cache:
                data = await self._get(project, f"/git/trees/{tree}")
                if data.get("truncated"):
                    raise ServiceError("GitHub: получено неполное дерево файлов.")
                nodes = data.get("tree")
                if not isinstance(nodes, list) or any(
                    not isinstance(node, dict) or not isinstance(node.get("path"), str)
                    for node in nodes
                ):
                    raise _unexpected_response(mutation=False)
                cache[tree] = {node["path"]: node for node in nodes}
            entry = cache[tree].get(name)
            if entry is None:
                return None
            kind = entry.get("type")
            if not isinstance(kind, str):
                raise _unexpected_response(mutation=False)
            if index == len(parts) - 1:
                mode = entry.get("mode")
                if not isinstance(mode, str):
                    raise _unexpected_response(mutation=False)
                if kind == "blob" and mode == "100644":
                    return cast(dict[str, Any], entry)
                break
            if kind != "tree":
                break
            tree = _read_sha(entry)
        raise UserError(f"Путь {path} должен вести к обычному файлу Markdown.")

    async def commit(
        self, project: Project, base: str, operation_id: str, changes: dict[str, str]
    ) -> str:
        token = await self._token(project.repository)
        response = await self._request(
            "POST",
            "/graphql",
            token,
            write="commit",
            json={
                "query": MUTATION,
                "variables": {
                    "input": {
                        "branch": {
                            "repositoryNameWithOwner": project.repository,
                            "branchName": project.branch,
                        },
                        "expectedHeadOid": base,
                        "message": {
                            "headline": "Update project documents",
                            "body": f"PM-Bot-Operation: {operation_id}",
                        },
                        "fileChanges": {
                            "additions": [
                                {"path": path, "contents": base64.b64encode(text.encode()).decode()}
                                for path, text in changes.items()
                            ]
                        },
                    }
                },
            },
        )
        commit = ((response.get("data") or {}).get("createCommitOnBranch") or {}).get("commit")
        if commit and commit.get("oid"):
            return str(commit["oid"])
        if response.get("errors"):
            # GitHub has returned different error codes for the expected-head check.
            errors = response["errors"]
            if any(error.get("type") == "INTERNAL" for error in errors):
                raise OutcomeUnknown("GitHub: внутренняя ошибка при записи.")
            try:
                current = await self.head(project)
            except ServiceError:
                raise OutcomeUnknown("GitHub: не удалось проверить вершину ветки.") from None
            if current != base:
                raise Conflict("Ветка GitHub изменилась.")
            raise ServiceError(
                "GitHub отклонил коммит. Проверьте права приложения и правила ветки."
            )
        raise OutcomeUnknown("GitHub: ответ не содержит SHA коммита.")

    async def lookup(self, project: Project, base: str, operation_id: str) -> CommitLookup:
        head = await self.head(project)
        sha = head
        for _ in range(100):
            if sha == base:
                return CommitLookup(None, True, head)
            data = await self._get(project, f"/git/commits/{sha}")
            parents = data.get("parents")
            message = data.get("message")
            if not isinstance(parents, list) or not isinstance(message, str):
                raise _unexpected_response(mutation=False)
            if (
                len(parents) == 1
                and _read_sha(parents[0]) == base
                and f"PM-Bot-Operation: {operation_id}" in message.splitlines()
            ):
                return CommitLookup(sha, True, head)
            if not parents:
                break
            sha = _read_sha(parents[0])
        return CommitLookup(None, False, head)

    async def _pages[T](
        self,
        project: Project,
        path: str,
        parse: Callable[[dict[str, Any]], T],
        *,
        query: dict[str, str] | None = None,
        exclude_pulls: bool = False,
        scope: TokenScope = "issues",
    ) -> list[T]:
        token = await self._token(project.repository, scope)
        route = f"/repos/{project.repository}{path}"
        page = 1
        items: list[T] = []
        while True:
            response = await self._send(
                "GET",
                route,
                token,
                params={**(query or {}), "per_page": 100, "page": page},
            )
            try:
                data = response.json()
                if not isinstance(data, list):
                    raise ValueError("Invalid collection")
                for row in data:
                    if not isinstance(row, dict):
                        raise ValueError("Invalid collection item")
                    if not (exclude_pulls and "pull_request" in row):
                        items.append(parse(row))
                next_link = response.links.get("next")
                if next_link is None:
                    return items
                # Only use the page number. The request keeps its original route and selectors.
                next_page = httpx.URL(next_link["url"]).params.get("page", "")
                if not re.fullmatch(r"[0-9]{1,10}", next_page) or int(next_page) <= page:
                    raise ValueError("Invalid next page")
                page = int(next_page)
            except (KeyError, TypeError, ValueError, httpx.InvalidURL):
                raise _unexpected_response(mutation=False) from None

    async def _issue_request[T](
        self,
        project: Project,
        method: Literal["GET", "POST", "PATCH"],
        path: str,
        parse: Callable[[dict[str, Any]], T],
        *,
        payload: dict[str, str] | None = None,
    ) -> T:
        mutation = method != "GET"
        try:
            token = await self._token(project.repository, "issues")
        except (GitHubRejected, GitHubRetry):
            raise
        except ServiceError as error:
            if mutation:
                raise GitHubNotSent(str(error)) from None
            raise
        request = {"json": payload} if payload is not None else {}
        data = await self._request(
            method,
            f"/repos/{project.repository}{path}",
            token,
            write="issue" if mutation else None,
            follow_redirects=False,
            **request,
        )
        try:
            return parse(data)
        except (KeyError, TypeError, ValueError):
            raise _unexpected_response(mutation=mutation) from None

    async def list_issues(self, project: Project) -> list[Issue]:
        return await self._pages(
            project,
            "/issues",
            _parse_issue,
            query={"state": "all", "sort": "created", "direction": "asc"},
            exclude_pulls=True,
        )

    async def get_issue(self, project: Project, number: int) -> Issue:
        return await self._issue_request(project, "GET", f"/issues/{number}", _parse_issue)

    async def create_issue(self, project: Project, title: str, body: str) -> Issue:
        return await self._issue_request(
            project, "POST", "/issues", _parse_issue, payload={"title": title, "body": body}
        )

    async def get_issue_parent(self, project: Project, number: int) -> Issue | None:
        try:
            return await self._issue_request(
                project, "GET", f"/issues/{number}/parent", _parse_issue
            )
        except GitHubRejected as error:
            if error.status_code != 404:
                raise
            return None

    async def create_sub_issue(self, project: Project, parent: int, title: str, body: str) -> int:
        owner, repo = project.repository.split("/")
        try:
            token = await self._token(project.repository, "issues")
            lookup = await self._request(
                "POST",
                "/graphql",
                token,
                json={
                    "query": SUB_ISSUE_PARENT,
                    "variables": {"owner": owner, "repo": repo, "number": parent},
                },
            )
            repository = lookup["data"]["repository"]
            repo_id, parent_id = repository["id"], repository["issue"]["id"]
            if not all(isinstance(value, str) and value for value in (repo_id, parent_id)):
                raise ValueError
        except (GitHubRejected, GitHubRetry):
            raise
        except (KeyError, TypeError, ValueError, ServiceError):
            raise GitHubNotSent("GitHub: не удалось проверить родительскую Issue.") from None

        # GitHub creates the issue and sets its parent in the same mutation.
        result = await self._request(
            "POST",
            "/graphql",
            token,
            write="issue",
            json={
                "query": CREATE_SUB_ISSUE,
                "variables": {
                    "input": {
                        "repositoryId": repo_id,
                        "parentIssueId": parent_id,
                        "title": title,
                        "body": body,
                    }
                },
            },
        )
        try:
            child = result["data"]["createIssue"]["issue"]
            number = child["number"]
            if (
                type(number) is int
                and number > 0
                and number != parent
                and child["parent"]["id"] == parent_id
            ):
                return number
        except (KeyError, TypeError):
            pass
        data, errors = result.get("data"), result.get("errors")
        if (
            (data is None or data == {"createIssue": None})
            and isinstance(errors, list)
            and errors
            and all(isinstance(error, dict) for error in errors)
        ):
            types = {str(error.get("type")) for error in errors}
            if types == {"RATE_LIMITED"}:
                raise GitHubRetry(None)
            if types and types <= {"FORBIDDEN", "NOT_FOUND", "UNPROCESSABLE", "VALIDATION"}:
                raise GitHubRejected(None, "GitHub отклонил создание подзадачи.")
        raise _unexpected_response(mutation=True)

    async def update_issue(
        self,
        project: Project,
        number: int,
        *,
        body: str | None = None,
        state_reason: CloseReason | None = None,
    ) -> Issue:
        payload = {}
        if body is not None:
            payload["body"] = body
        if state_reason is not None:
            payload["state"] = "closed"
            payload["state_reason"] = state_reason
        return await self._issue_request(
            project, "PATCH", f"/issues/{number}", _parse_issue, payload=payload
        )

    async def list_issue_comments(self, project: Project, number: int) -> list[IssueComment]:
        return await self._pages(project, f"/issues/{number}/comments", _parse_issue_comment)

    async def create_issue_comment(self, project: Project, number: int, body: str) -> IssueComment:
        return await self._issue_request(
            project,
            "POST",
            f"/issues/{number}/comments",
            _parse_issue_comment,
            payload={"body": body},
        )

    async def update_issue_comment(
        self, project: Project, comment_id: int, body: str
    ) -> IssueComment:
        return await self._issue_request(
            project,
            "PATCH",
            f"/issues/comments/{comment_id}",
            _parse_issue_comment,
            payload={"body": body},
        )

    async def issue_bot_login(self, project: Project) -> str:
        if self._issue_bot_login is None:
            data = await self._request("GET", "/app", self._app_bearer(time.time()))
            slug = data.get("slug")
            if not isinstance(slug, str) or not re.fullmatch(r"[a-zA-Z0-9-]+", slug):
                raise _unexpected_response(mutation=False)
            self._issue_bot_login = f"{slug}[bot]"
        return self._issue_bot_login
