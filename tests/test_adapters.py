import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from openai import AsyncOpenAI

from pm_bot.domain import Conflict, Note, OutcomeUnknown, Project, Room, ServiceError, UserError
from pm_bot.github import CommitLookup, GitHub, branch_name
from pm_bot.model import EditorContextTooLarge, OpenAIEditor
from pm_bot.telegram import TelegramAPI


@pytest.fixture
def github_key() -> bytes:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


async def test_github_scoped_app_token_snapshot_and_atomic_commit(github_key: bytes) -> None:
    project = Project("pm", "team/app", "docs/live", ("docs/a.md", "docs/new.md"))
    head = "base"
    commit_id = "op-id"
    calls: list[str] = []
    markdown = "# Срок\r\nСогласовано.\r\n"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal head
        path = request.url.path
        calls.append(path)
        repo = "/repos/team/app"
        if path == f"{repo}/installation":
            assert request.headers["Authorization"].startswith("Bearer ey")
            return httpx.Response(200, json={"id": 671})
        if path == "/app/installations/671/access_tokens":
            assert json.loads(request.content)["repositories"] == ["app"]
            return httpx.Response(201, json={"token": "test-installation-token"})
        assert request.headers["Authorization"] == "Bearer test-installation-token"
        if path == f"{repo}/git/ref/heads/docs/live":
            return httpx.Response(200, json={"object": {"sha": head}})
        if path == f"{repo}/git/commits/base":
            return httpx.Response(200, json={"tree": {"sha": "tree-root"}})
        if path == f"{repo}/git/trees/tree-root":
            return httpx.Response(
                200, json={"tree": [{"path": "docs", "type": "tree", "sha": "subtree"}]}
            )
        if path == f"{repo}/git/trees/subtree":
            return httpx.Response(
                200,
                json={
                    "tree": [
                        {
                            "path": "a.md",
                            "type": "blob",
                            "mode": "100644",
                            "sha": "blob",
                            "size": len(markdown.encode()),
                        },
                        {"path": "link.md", "type": "blob", "mode": "120000", "sha": "linked-blob"},
                    ]
                },
            )
        if path == f"{repo}/git/blobs/blob":
            return httpx.Response(
                200,
                json={
                    "encoding": "base64",
                    "content": base64.encodebytes(markdown.encode()).decode(),
                },
            )
        if path == "/graphql":
            args = json.loads(request.content)["variables"]["input"]
            assert args["branch"] == {
                "repositoryNameWithOwner": "team/app",
                "branchName": "docs/live",
            }
            assert args["expectedHeadOid"] == "base"
            assert args["message"]["body"] == f"PM-Bot-Operation: {commit_id}"
            assert {
                item["path"]: base64.b64decode(item["contents"]).decode()
                for item in args["fileChanges"]["additions"]
            } == {
                "docs/a.md": markdown,
                "docs/new.md": "# Чеклист\n",
            }
            if head != "base":
                return httpx.Response(200, json={"errors": [{"type": "STALE_DATA"}]})
            head = "new-sha"
            return httpx.Response(
                200, json={"data": {"createCommitOnBranch": {"commit": {"oid": head}}}}
            )
        if path == f"{repo}/git/commits/new-sha":
            return httpx.Response(
                200,
                json={
                    "message": f"Update project documents\n\nPM-Bot-Operation: {commit_id}",
                    "parents": [{"sha": "base"}],
                },
            )
        raise AssertionError(path)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        github = GitHub(client, 101, github_key)
        assert await github.head(project) == "base"
        assert await github.read(project, "base", list(project.paths)) == {
            "docs/a.md": markdown,
            "docs/new.md": None,
        }
        with pytest.raises(UserError, match="обычному файлу"):
            await github.read(project, "base", ["docs/link.md"])
        changes = {"docs/a.md": markdown, "docs/new.md": "# Чеклист\n"}
        assert await github.commit(project, "base", commit_id, changes) == "new-sha"
        assert await github.lookup(project, "base", commit_id) == CommitLookup(
            "new-sha", True, "new-sha"
        )
        with pytest.raises(Conflict):
            await github.commit(project, "base", commit_id, changes)
        assert calls.count("/app/installations/671/access_tokens") == 1


@pytest.mark.parametrize(
    "failure", [httpx.ReadTimeout, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ConnectError]
)
async def test_github_commit_network_error_is_unknown(
    github_key: bytes, failure: type[httpx.RequestError]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/installation"):
            return httpx.Response(200, json={"id": 1})
        if request.url.path.endswith("/access_tokens"):
            return httpx.Response(201, json={"token": "test-key"})
        raise failure("confidential adapter details")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        github = GitHub(client, 1, github_key)
        with pytest.raises(OutcomeUnknown, match="соединение"):
            await github.commit(Project("p", "org/repo", "main", ()), "base", "op", {"a.md": "# A"})


@pytest.mark.parametrize(
    "branch", ["", "../refs", "docs//live", "a/.git", "a.lock", "with spaces", "@"]
)
def test_branch_validation(branch: str) -> None:
    with pytest.raises(UserError):
        branch_name(branch)


async def test_telegram_polling_and_files_use_right_topic() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        calls.append(method)
        if method == "getMe":
            return httpx.Response(
                200, json={"ok": True, "result": {"id": 42, "username": "docsbot"}}
            )
        if method == "getUpdates":
            assert json.loads(request.content) == {
                "offset": 32,
                "timeout": 25,
                "allowed_updates": ["message", "edited_message", "callback_query"],
            }
            return httpx.Response(200, json={"ok": True, "result": [{"update_id": 32}]})
        if method == "sendMessage":
            body = json.loads(request.content)
            assert body["chat_id"] == -10012345
            assert "message_thread_id" not in body
        if method == "sendDocument":
            request_body = request.content
            assert b'name="message_thread_id"\r\n\r\n99' in request_body
            assert b'filename="requirements.md"' in request_body
            assert "Обновлённый документ".encode() in request_body
            markup = request_body.split(b'name="reply_markup"\r\n\r\n', 1)[1].split(b"\r\n", 1)[0]
            assert json.loads(markup) == {
                "inline_keyboard": [[{"text": "✅", "callback_data": "approve:operation"}]]
            }
        if method == "answerCallbackQuery":
            assert json.loads(request.content) == {"callback_query_id": "cb-1", "text": ""}
        if method == "editMessageCaption":
            assert json.loads(request.content) == {
                "chat_id": -10012345,
                "message_id": 4,
                "caption": "✅ Документы обновлены",
                "reply_markup": {"inline_keyboard": []},
            }
            return httpx.Response(
                400,
                json={"ok": False, "description": "Bad Request: message is not modified"},
            )
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 4}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        telegram = TelegramAPI(client, "test-telegram-token")
        assert await telegram.identity() == (42, "docsbot")
        assert await telegram.poll(32) == [{"update_id": 32}]
        await telegram.send(Room(-10012345), "ok")
        room = Room(-10012345, 99)
        message_id = await telegram.document(
            room,
            "docs/requirements.md",
            "Обновлённый документ",
            "text/markdown",
            buttons=(("✅", "approve:operation"),),
        )
        assert message_id == 4
        await telegram.answer_callback("cb-1")
        await telegram.edit_caption(room, message_id, "✅ Документы обновлены")
    assert calls == [
        "getMe",
        "getUpdates",
        "sendMessage",
        "sendDocument",
        "answerCallbackQuery",
        "editMessageCaption",
    ]


async def test_openai_responses_use_typed_output_and_only_needed_input() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        body: dict[str, Any] = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["store"] is False
        assert body["text"]["format"]["type"] == "json_schema"
        assert body["text"]["format"]["strict"] is True
        assert not body.get("tools")
        inputs = json.loads(body["input"])
        assert "240123456" not in body["input"]
        assert inputs["messages"] == [{"id": 12, "text": "Решили в пятницу", "author": 1}]
        result: dict[str, Any]
        if body["text"]["format"]["name"] == "Decision":
            assert inputs["allowed_paths"] == ["docs/requirements.md"]
            assert "documents" not in inputs
            result = {
                "action": "change",
                "explanation": "Приняли срок",
                "paths": ["docs/requirements.md"],
                "source_ids": [12],
            }
        else:
            assert inputs["documents"] == {"docs/requirements.md": "# Deadline\nTBD"}
            result = {
                "explanation": "Срок",
                "files": [
                    {
                        "path": "docs/requirements.md",
                        "new_file": None,
                        "replacements": [{"before": "TBD", "after": "Пятница"}],
                    }
                ],
            }
        return httpx.Response(
            200,
            json={
                "id": "resp_mock",
                "object": "response",
                "created_at": 1.0,
                "model": "test-model",
                "status": "completed",
                "parallel_tool_calls": False,
                "tools": [],
                "tool_choice": "none",
                "output": [
                    {
                        "id": "msg_mock",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "annotations": [], "text": json.dumps(result)}
                        ],
                    }
                ],
            },
        )

    async with AsyncOpenAI(
        api_key="test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        editor = OpenAIEditor(client, "test-model")
        notes = [Note(12, "Решили в пятницу", 19, 1000, 1000, 240123456)]
        decision = await editor.classify("proactive", "", notes, [12], ("docs/requirements.md",))
        assert decision.action == "change"
        plan = await editor.edit(decision, "", notes, {"docs/requirements.md": "# Deadline\nTBD"})
        assert plan.files[0].replacements[0].after == "Пятница"


async def test_openai_failure_is_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "provider details"}})

    async with AsyncOpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        editor = OpenAIEditor(client, "test-model")
        with pytest.raises(ServiceError, match="^OpenAI: запрос"):
            await editor.classify("proactive", "", [], [], ("docs/requirements.md",))


@pytest.mark.parametrize("truncated_output", [False, True])
async def test_openai_editor_reports_context_limit(truncated_output: bool) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if not truncated_output:
            return httpx.Response(
                400,
                json={"error": {"code": "context_length_exceeded", "message": "provider details"}},
            )
        return httpx.Response(
            200,
            json={
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [
                    {
                        "type": "message",
                        "status": "incomplete",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": '{"explanation":'}],
                    }
                ],
            },
        )

    async with AsyncOpenAI(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    ) as client:
        editor = OpenAIEditor(client, "test-model")
        with pytest.raises(EditorContextTooLarge, match="превыша"):
            await editor.classify("proactive", "", [], [], ("docs/requirements.md",))


def test_cli_checks_configuration_without_external_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, github_key: bytes
) -> None:
    from pm_bot.main import main

    key_file = tmp_path / "github.pem"
    key_file.write_bytes(github_key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["pm-bot", "--check-config"])
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("GITHUB_APP_ID", "100")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_FILE", str(key_file))
    monkeypatch.setenv("PROJECT_OPERATOR_ID", "42")
    assert main() == 0
    key_file.write_bytes(b"not an RSA key")
    assert main() == 2


def test_cli_accepts_base64_github_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, github_key: bytes
) -> None:
    from pm_bot.main import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["pm-bot", "--check-config"])
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("GITHUB_APP_ID", "100")
    monkeypatch.delenv("GITHUB_APP_PRIVATE_KEY_FILE", raising=False)
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_BASE64", base64.b64encode(github_key).decode())
    monkeypatch.setenv("PROJECT_OPERATOR_ID", "42")
    assert main() == 0
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_BASE64", "invalid base64!")
    assert main() == 2
