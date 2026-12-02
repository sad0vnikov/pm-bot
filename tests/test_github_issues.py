import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from pm_bot.domain import Issue, IssueComment, OutcomeUnknown, Project, ServiceError
from pm_bot.github import GitHub, GitHubNotSent, GitHubRejected, GitHubRetry

PROJECT = Project("pm", "team/app", "main", ())
REPO = "/repos/team/app"
PRIVATE_ERROR = "private GitHub response details"


@pytest.fixture(autouse=True)
def app_jwt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pm_bot.github.jwt.encode", lambda *args, **kwargs: "app-jwt")


def issue(
    number: int,
    *,
    body: str | None = None,
    state: str = "open",
    author: str = "person",
    app_id: int | None = None,
) -> dict[str, Any]:
    return {
        "number": number,
        "title": f"Issue {number}",
        "body": body,
        "state": state,
        "html_url": f"https://github.com/team/app/issues/{number}",
        "user": {"login": author},
        "performed_via_github_app": {"id": app_id} if app_id is not None else None,
    }


def client_for(
    handle_repo: Callable[[httpx.Request], httpx.Response],
    scopes: list[str] | None = None,
) -> httpx.AsyncClient:
    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        token = request.headers["Authorization"]
        if path == f"{REPO}/installation":
            assert token == "Bearer app-jwt"
            return httpx.Response(200, json={"id": 17})
        if path == "/app/installations/17/access_tokens":
            assert token == "Bearer app-jwt"
            payload = json.loads(request.content)
            assert payload["repositories"] == ["app"]
            ((scope, permission),) = payload["permissions"].items()
            assert permission == "write"
            if scopes is not None:
                scopes.append(scope)
            return httpx.Response(201, json={"token": f"{scope}-token"})
        if path == "/app":
            assert token == "Bearer app-jwt"
        elif path.startswith(f"{REPO}/issues"):
            assert token == "Bearer issues-token"
        elif path.startswith(f"{REPO}/git"):
            assert token == "Bearer contents-token"
        return handle_repo(request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


async def test_issue_pages_filter_pull_requests_and_use_separate_token() -> None:
    scopes: list[str] = []
    pull_request = {**issue(2), "pull_request": {"url": "https://api.github.com/pull/2"}}

    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == f"{REPO}/git/ref/heads/main":
            return httpx.Response(200, json={"object": {"sha": "commit-sha"}})
        if path == f"{REPO}/issues/2":
            return httpx.Response(200, json=pull_request)
        assert path == f"{REPO}/issues"
        params = request.url.params
        assert params["state"] == "all"
        assert params["per_page"] == "100"
        assert params["sort"] == "created"
        if params["page"] == "1":
            return httpx.Response(
                200,
                json=[issue(1), pull_request],
                headers={
                    "Link": '<https://api.github.com/repositories/15/issues?page=2>; rel="next"'
                },
            )
        assert params["page"] == "2"
        return httpx.Response(200, json=[issue(3, state="closed", author="app[bot]", app_id=101)])

    async with client_for(handle, scopes) as client:
        github = GitHub(client, 101, b"ignored")
        assert await github.head(PROJECT) == "commit-sha"
        issues = await github.list_issues(PROJECT)
        assert issues == [
            Issue(1, "Issue 1", "", "open", "https://github.com/team/app/issues/1", "person"),
            Issue(
                3, "Issue 3", "", "closed", "https://github.com/team/app/issues/3", "app[bot]", 101
            ),
        ]
        with pytest.raises(GitHubRejected) as rejected:
            await github.get_issue(PROJECT, 2)
        assert rejected.value.status_code == 404
        assert await github.head(PROJECT) == "commit-sha"
    assert scopes == ["contents", "issues"]


@pytest.mark.parametrize(
    ("result", "failure"),
    [
        ({"data": {"createIssue": {"issue": {"number": 43, "parent": {"id": "parent"}}}}}, None),
        ({"data": {"createIssue": {"issue": {"number": 43, "parent": None}}}}, OutcomeUnknown),
        ({"data": {"createIssue": None}, "errors": [{"type": "FORBIDDEN"}]}, GitHubRejected),
    ],
)
async def test_sub_issue_creation_uses_parent_node_in_mutation(
    result: dict[str, Any], failure: type[ServiceError] | None
) -> None:
    scopes: list[str] = []
    queries: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/graphql"
        assert request.headers["Authorization"] == "Bearer issues-token"
        payload = json.loads(request.content)
        queries.append(payload["query"])
        if len(queries) == 1:
            assert payload["variables"] == {"owner": "team", "repo": "app", "number": 42}
            return httpx.Response(
                200, json={"data": {"repository": {"id": "repo", "issue": {"id": "parent"}}}}
            )
        assert "createIssue" in payload["query"]
        assert payload["variables"] == {
            "input": {
                "repositoryId": "repo",
                "parentIssueId": "parent",
                "title": "Show the row number",
                "body": "Details",
            },
        }
        return httpx.Response(200, json=result)

    async with client_for(handle, scopes) as client:
        github = GitHub(client, 101, b"ignored")
        if failure is None:
            assert (
                await github.create_sub_issue(PROJECT, 42, "Show the row number", "Details") == 43
            )
        else:
            with pytest.raises(failure):
                await github.create_sub_issue(PROJECT, 42, "Show the row number", "Details")
    assert len(queries) == 2
    assert scopes == ["issues"]


async def test_sub_issue_parent_uses_rest_and_returns_none_for_no_parent() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        if request.url.path == f"{REPO}/issues/43/parent":
            return httpx.Response(200, json=issue(42))
        assert request.url.path == f"{REPO}/issues/44/parent"
        return httpx.Response(404, json={"message": "No parent"})

    async with client_for(handle) as client:
        github = GitHub(client, 101, b"ignored")
        parent = await github.get_issue_parent(PROJECT, 43)
        assert parent is not None and parent.number == 42
        assert await github.get_issue_parent(PROJECT, 44) is None


async def test_issue_and_comment_writes_return_app_provenance() -> None:
    comment = {
        "id": 42,
        "body": "fragment",
        "user": {"login": "project-docs[bot]"},
        "performed_via_github_app": {"id": 101},
    }
    human_comment = {
        "id": 40,
        "body": "manual",
        "user": {"login": "human"},
        "performed_via_github_app": None,
    }
    app_lookups = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal app_lookups
        path = request.url.path
        data = json.loads(request.content) if request.content else None
        if path == "/app":
            app_lookups += 1
            return httpx.Response(200, json={"slug": "project-docs"})
        if path == f"{REPO}/issues":
            assert request.method == "POST"
            assert data == {"title": "Issue 7", "body": "initial"}
            return httpx.Response(201, json=issue(7, body="initial", app_id=101))
        if path == f"{REPO}/issues/7":
            if request.method == "GET":
                return httpx.Response(200, json=issue(7, body="initial", app_id=101))
            assert request.method == "PATCH"
            assert data == {"body": "changed", "state": "closed", "state_reason": "completed"}
            return httpx.Response(200, json=issue(7, body="changed", state="closed", app_id=101))
        if path == f"{REPO}/issues/7/comments":
            if request.method == "GET":
                if request.url.params["page"] == "1":
                    next_url = "https://api.github.com/repos/team/app/issues/7/comments?page=2"
                    return httpx.Response(
                        200, json=[human_comment], headers={"Link": f'<{next_url}>; rel="next"'}
                    )
                assert request.url.params["page"] == "2"
                return httpx.Response(200, json=[comment])
            assert request.method == "POST"
            assert data == {"body": "fragment"}
            return httpx.Response(201, json=comment)
        assert path == f"{REPO}/issues/comments/42"
        assert request.method == "PATCH"
        assert data == {"body": "updated"}
        return httpx.Response(200, json={**comment, "body": "updated"})

    async with client_for(handle) as client:
        github = GitHub(client, 101, b"ignored")
        created = await github.create_issue(PROJECT, "Issue 7", "initial")
        assert created.app_id == 101
        assert await github.get_issue(PROJECT, 7) == created
        updated = await github.update_issue(PROJECT, 7, body="changed", state_reason="completed")
        assert (updated.state, updated.body) == ("closed", "changed")
        ours = IssueComment(42, "fragment", "project-docs[bot]", 101)
        assert await github.create_issue_comment(PROJECT, 7, "fragment") == ours
        assert await github.list_issue_comments(PROJECT, 7) == [
            IssueComment(40, "manual", "human"),
            ours,
        ]
        comment_update = await github.update_issue_comment(PROJECT, 42, "updated")
        assert comment_update == IssueComment(42, "updated", "project-docs[bot]", 101)
        assert await github.issue_bot_login(PROJECT) == "project-docs[bot]"
        assert await github.issue_bot_login(PROJECT) == "project-docs[bot]"
    assert app_lookups == 1


@pytest.mark.parametrize("failure", ["timeout", "server", "malformed"])
async def test_uncertain_issue_write_is_sanitized(failure: str) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        if failure == "timeout":
            raise httpx.ReadTimeout(PRIVATE_ERROR)
        if failure == "server":
            return httpx.Response(503, json={"message": PRIVATE_ERROR})
        return httpx.Response(201, json={"wrong_field": PRIVATE_ERROR})

    async with client_for(handle) as client:
        github = GitHub(client, 101, b"ignored")
        with pytest.raises(OutcomeUnknown) as error:
            await github.create_issue(PROJECT, "Issue 7", "body")
    assert PRIVATE_ERROR not in str(error.value)


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ConnectError])
@pytest.mark.parametrize("method", ["POST", "PATCH"])
async def test_issue_write_connection_failures_are_known_not_sent(
    failure: type[httpx.RequestError], method: str
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == method
        raise failure(PRIVATE_ERROR)

    async with client_for(handle) as client:
        github = GitHub(client, 101, b"ignored")
        with pytest.raises(GitHubNotSent) as error:
            if method == "POST":
                await github.create_issue(PROJECT, "Issue", "body")
            else:
                await github.update_issue_comment(PROJECT, 42, "body")
    assert PRIVATE_ERROR not in str(error.value)


async def test_issue_write_failure_sending_body_remains_uncertain() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == f"{REPO}/issues/7/comments"
        raise httpx.WriteError(PRIVATE_ERROR)

    async with client_for(handle) as client:
        github = GitHub(client, 101, b"ignored")
        with pytest.raises(OutcomeUnknown) as error:
            await github.create_issue_comment(PROJECT, 7, "body")
    assert PRIVATE_ERROR not in str(error.value)


@pytest.mark.parametrize(
    ("status", "headers", "message", "retry_after"),
    [
        (429, {"Retry-After": "30"}, PRIVATE_ERROR, 30),
        (403, {}, "You've exceeded a secondary rate limit", None),
        (403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1020"}, PRIVATE_ERROR, 21),
    ],
)
async def test_rate_limit_has_definitive_result_and_retry_hint(
    status: int,
    headers: dict[str, str],
    message: str,
    retry_after: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pm_bot.github.time.time", lambda: 1000)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "PATCH"
        return httpx.Response(status, json={"message": message}, headers=headers)

    async with client_for(handle) as client:
        github = GitHub(client, 101, b"ignored")
        with pytest.raises(GitHubRetry) as error:
            await github.update_issue(PROJECT, 7, state_reason="not_planned")
    assert error.value.retry_after == retry_after
    assert message not in str(error.value)


async def test_access_denial_and_incomplete_page_do_not_report_success() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "PATCH":
            return httpx.Response(403, json={"message": PRIVATE_ERROR})
        return httpx.Response(
            200,
            json=[issue(1)],
            headers={"Link": '<https://api.github.com/issues?page=1>; rel="next"'},
        )

    async with client_for(handle) as client:
        github = GitHub(client, 101, b"ignored")
        with pytest.raises(GitHubRejected) as rejection:
            await github.update_issue_comment(PROJECT, 42, "new")
        assert rejection.value.status_code == 403
        assert PRIVATE_ERROR not in str(rejection.value)
        with pytest.raises(ServiceError, match="неожиданный ответ"):
            await github.list_issues(PROJECT)


@pytest.mark.parametrize(
    ("invalid_path", "invalid_payload"),
    [
        ("/git/ref/heads/main", {"object": None}),
        ("/git/commits/commit", {"tree": {"unexpected": True}}),
        ("/git/trees/tree", {"tree": [{"path": "doc.md", "type": []}]}),
        ("/git/blobs/blob", {"encoding": "base64", "content": None}),
    ],
)
async def test_malformed_document_responses_raise_service_error(
    invalid_path: str, invalid_payload: dict[str, Any]
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix(REPO)
        if path == invalid_path:
            return httpx.Response(200, json=invalid_payload)
        if path == "/git/commits/commit":
            return httpx.Response(200, json={"tree": {"sha": "tree"}})
        assert path == "/git/trees/tree"
        return httpx.Response(
            200,
            json={
                "tree": [
                    {"path": "doc.md", "type": "blob", "mode": "100644", "sha": "blob", "size": 0}
                ]
            },
        )

    async with client_for(handle) as client:
        github = GitHub(client, 101, b"ignored")
        with pytest.raises(ServiceError, match="неожиданный ответ"):
            if invalid_path == "/git/ref/heads/main":
                await github.head(PROJECT)
            else:
                await github.read(PROJECT, "commit", ["doc.md"])


async def test_issue_create_failure_acquiring_token_is_known_not_sent() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"{REPO}/installation":
            return httpx.Response(200, json={"id": 17})
        assert request.url.path == "/app/installations/17/access_tokens"
        return httpx.Response(201, json={"unexpected": PRIVATE_ERROR})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        github = GitHub(client, 101, b"ignored")
        with pytest.raises(GitHubNotSent, match="неожиданный ответ"):
            await github.create_issue(PROJECT, "Issue", "body")
