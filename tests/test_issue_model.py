import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from pm_bot.db import IssueLink
from pm_bot.domain import Issue, ServiceError
from pm_bot.issue_model import IssueContextTooLarge, OpenAIIssuePlanner


def model_response(status: str, output: str, *, reason: str | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_issues",
            "object": "response",
            "created_at": 1.0,
            "model": "test-model",
            "status": status,
            "parallel_tool_calls": False,
            "tools": [],
            "tool_choice": "none",
            "incomplete_details": {"reason": reason} if reason else None,
            "output": [
                {
                    "id": "msg_issues",
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": [{"type": "output_text", "annotations": [], "text": output}],
                }
            ],
        },
    )


async def test_issue_planner_sends_documents_and_issue_projections_in_one_typed_request() -> None:
    requests = 0
    path = "docs/requirements.md"
    quote = "- [ ] Add filters to the list (#17)"
    documents = {path: f"# Requirements\n{quote}"}
    issue = Issue(
        number=17,
        title="Add filters to the list",
        body="List settings",
        state="closed",
        url="https://github.com/org/repo/issues/17",
    )
    link = IssueLink(
        project_slug="internal-project-id",
        key="filters-id",
        issue_number=17,
        title="Add filters to the list",
        summary="List settings",
        comment_id=94285,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        assert request.url.path == "/v1/responses"
        body: dict[str, Any] = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["store"] is False
        assert not body.get("tools")
        output_format = body["text"]["format"]
        assert output_format["type"] == "json_schema"
        assert output_format["name"] == "IssuePlan"
        assert output_format["strict"] is True
        assert output_format["schema"]["$defs"]["IssueTask"]["additionalProperties"] is False
        payload = json.loads(body["input"])
        assert payload == {
            "documents": documents,
            "issues": [
                {
                    "number": issue.number,
                    "title": issue.title,
                    "body": issue.body,
                    "state": issue.state,
                    "url": issue.url,
                }
            ],
            "links": [
                {
                    "key": link.key,
                    "issue_number": link.issue_number,
                    "title": link.title,
                    "summary": link.summary,
                }
            ],
        }
        result = {
            "tasks": [
                {
                    "title": issue.title,
                    "summary": issue.body,
                    "status": "open",
                    "evidence": [{"path": path, "quote": quote}],
                    "match": "existing",
                    "issue_number": 17,
                    "link_key": link.key,
                }
            ]
        }
        return model_response("completed", json.dumps(result))

    async with AsyncOpenAI(
        api_key="test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        plan = await OpenAIIssuePlanner(client, "test-model").plan(documents, [issue], [link])
    assert requests == 1
    assert plan.tasks[0].issue_number == 17
    assert plan.tasks[0].evidence[0].quote == quote


@pytest.mark.parametrize(
    "provider_response",
    [
        lambda: httpx.Response(
            400,
            json={"error": {"code": "context_length_exceeded", "message": "provider details"}},
        ),
        lambda: model_response("incomplete", '{"tasks":[', reason="max_output_tokens"),
    ],
)
async def test_issue_planner_reports_model_limits(
    provider_response: Callable[[], httpx.Response],
) -> None:
    async with AsyncOpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _request: provider_response())
        ),
    ) as client:
        with pytest.raises(IssueContextTooLarge, match="превыша"):
            planner = OpenAIIssuePlanner(client, "test-model")
            await planner.plan({"requirements.md": "# Spec"}, [], [])


async def test_issue_planner_rejects_malformed_model_output() -> None:
    async with AsyncOpenAI(
        api_key="test-key",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: model_response("completed", '{"tasks":[],"other":"unexpected"}')
            )
        ),
    ) as client:
        with pytest.raises(ServiceError, match="не прошёл проверку"):
            planner = OpenAIIssuePlanner(client, "test-model")
            await planner.plan({"requirements.md": "# Spec"}, [], [])


@pytest.mark.parametrize(
    "provider_response",
    [
        lambda: httpx.Response(200, text="proxy response"),
        lambda: httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            text="malformed JSON from proxy",
        ),
        lambda: httpx.Response(200, json={"status": "completed", "output": None}),
        lambda: httpx.Response(200, json={"status": "completed", "output": [None]}),
    ],
)
async def test_issue_planner_rejects_unexpected_success_response(
    provider_response: Callable[[], httpx.Response],
) -> None:
    async with AsyncOpenAI(
        api_key="test-key",
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _request: provider_response())
        ),
    ) as client:
        with pytest.raises(ServiceError, match="неожиданный ответ"):
            await OpenAIIssuePlanner(client, "test-model").plan({}, [], [])
