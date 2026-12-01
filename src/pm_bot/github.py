import base64
import re
import time
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import quote

import httpx
import jwt

from pm_bot.domain import (
    MAX_DOCUMENT_BYTES,
    Conflict,
    OutcomeUnknown,
    Project,
    ServiceError,
    UserError,
)

MUTATION = """
mutation($input: CreateCommitOnBranchInput!) {
  createCommitOnBranch(input: $input) { commit { oid } }
}
"""


@dataclass(frozen=True)
class CommitLookup:
    commit: str | None
    base_reached: bool
    head: str


@dataclass(frozen=True)
class AccessToken:
    value: str
    expires_at: float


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
        self.tokens: dict[str, AccessToken] = {}

    async def _request(
        self, method: str, route: str, token: str, *, mutation: bool = False, **kwargs: Any
    ) -> dict[str, Any]:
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
        except httpx.RequestError:
            error = OutcomeUnknown if mutation else ServiceError
            raise error("GitHub: соединение прервалось.") from None
        if not response.is_success:
            error = OutcomeUnknown if mutation and response.status_code >= 500 else ServiceError
            raise error(f"GitHub: HTTP {response.status_code}.")
        try:
            parsed = response.json()
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
        error = OutcomeUnknown if mutation else ServiceError
        raise error("GitHub: неожиданный ответ API.")

    async def _token(self, repository: str) -> str:
        key = repository.casefold()
        now = time.time()
        cached = self.tokens.get(key)
        if cached and cached.expires_at > now:
            return cached.value
        try:
            bearer = jwt.encode(
                {"iat": int(now) - 60, "exp": int(now) + 540, "iss": str(self.app_id)},
                self.private_key,
                algorithm="RS256",
            )
        except (jwt.PyJWTError, ValueError):
            raise ServiceError("GitHub: проверьте приватный ключ приложения.") from None
        installation = await self._request("GET", f"/repos/{repository}/installation", bearer)
        token = await self._request(
            "POST",
            f"/app/installations/{int(installation['id'])}/access_tokens",
            bearer,
            json={"repositories": [repository.split("/")[1]], "permissions": {"contents": "write"}},
        )
        value = str(token["token"])
        self.tokens[key] = AccessToken(value, now + 50 * 60)
        return value

    async def _get(self, project: Project, path: str) -> dict[str, Any]:
        token = await self._token(project.repository)
        return await self._request("GET", f"/repos/{project.repository}{path}", token)

    async def head(self, project: Project) -> str:
        data = await self._get(project, f"/git/ref/heads/{quote(project.branch, safe='/')}")
        return str(data["object"]["sha"])

    async def read(self, project: Project, sha: str, paths: list[str]) -> dict[str, str | None]:
        commit = await self._get(project, f"/git/commits/{sha}")
        root = str(commit["tree"]["sha"])
        trees: dict[str, dict[str, Any]] = {}
        result: dict[str, str | None] = {}
        for path in paths:
            blob = await self._file_entry(project, root, path, trees)
            if blob is None:
                result[path] = None
                continue
            if int(blob["size"]) > MAX_DOCUMENT_BYTES:
                raise UserError(f"Файл {path} превышает 64 КиБ.")
            raw = await self._get(project, f"/git/blobs/{blob['sha']}")
            try:
                if raw["encoding"] != "base64":
                    raise ValueError("unexpected encoding")
                contents = base64.b64decode("".join(raw["content"].split()), validate=True).decode()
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
                cache[tree] = {node["path"]: node for node in data["tree"]}
            entry = cache[tree].get(name)
            if entry is None:
                return None
            if index == len(parts) - 1:
                if entry["type"] == "blob" and entry["mode"] == "100644":
                    return cast(dict[str, Any], entry)
                break
            if entry["type"] != "tree":
                break
            tree = str(entry["sha"])
        raise UserError(f"Путь {path} должен вести к обычному файлу Markdown.")

    async def commit(
        self, project: Project, base: str, operation_id: str, changes: dict[str, str]
    ) -> str:
        token = await self._token(project.repository)
        response = await self._request(
            "POST",
            "/graphql",
            token,
            mutation=True,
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
            parents = data["parents"]
            if (
                len(parents) == 1
                and parents[0]["sha"] == base
                and f"PM-Bot-Operation: {operation_id}" in data["message"].splitlines()
            ):
                return CommitLookup(sha, True, head)
            if not parents:
                break
            sha = str(parents[0]["sha"])
        return CommitLookup(None, False, head)
