from pathlib import Path

import pytest
from pydantic import ValidationError

from pm_bot.config import Settings
from pm_bot.db import Store
from pm_bot.domain import (
    DAY,
    EditPlan,
    FileEdit,
    Note,
    Replacement,
    Room,
    UserError,
    apply_edits,
    validate_path,
)


@pytest.mark.parametrize(
    "path", ["/x.md", "../x.md", ".git/x.md", "doc//x.md", "check.csv", "x\\y.md"]
)
def test_path_scope(path: str) -> None:
    with pytest.raises(UserError):
        validate_path(path)


def test_atomic_edits_and_preservation() -> None:
    originals = {"docs/требования.md": "# Срок\r\nСрок: TBD\r\n", "notes.md": None}
    plan = EditPlan(
        explanation="",
        files=[
            FileEdit(
                path="docs/требования.md",
                new_file=None,
                replacements=[
                    Replacement(before="TBD", after="пятница"),
                ],
            ),
            FileEdit(path="notes.md", new_file="# Решения\n", replacements=[]),
        ],
    )
    assert apply_edits(plan, originals) == {
        "docs/требования.md": "# Срок\r\nСрок: пятница\r\n",
        "notes.md": "# Решения\n",
    }
    plan.files[1].path = "unlisted.md"
    with pytest.raises(UserError):
        apply_edits(plan, originals)
    assert originals["notes.md"] is None


@pytest.mark.parametrize("before", ["", "TBD", "absent"])
def test_ambiguous_replacement_is_rejected(before: str) -> None:
    plan = EditPlan(
        explanation="",
        files=[
            FileEdit(
                path="doc.md",
                new_file=None,
                replacements=[Replacement(before=before, after="готово")],
            )
        ],
    )
    with pytest.raises(UserError):
        apply_edits(plan, {"doc.md": "TBD TBD"})


def test_durable_polling_deduplicates_before_ack(tmp_path: Path) -> None:
    path = tmp_path / "bot.sqlite3"
    store = Store(path)
    store.ingest([{"update_id": 123}], 1)
    assert store.poll_offset(1) == 124
    store.close()

    store = Store(path)
    assert store.next_update() == (123, '{"update_id": 123}')
    store.finish_update(123)
    store.ingest([{"update_id": 123}], 2)
    assert store.next_update() is None
    assert store.poll_offset(7 * DAY) is None
    store.close()


def test_custom_interval_survives_restart_and_message_edit(tmp_path: Path) -> None:
    path = tmp_path / "bot.sqlite3"
    store = Store(path)
    room = Room(-10012345001, 1)
    for index in range(50):
        now = 100_000 + 6 * index
        store.remember(room, Note(index, str(index), index, now, now, 1))
    store.close()

    store = Store(path, update_interval_minutes=15)
    store.remember(room, Note(0, "edited", 50, 100_000, 100_800, 1))
    assert store.due_room(100_899) is None
    assert store.due_room(100_900) == room
    assert [entry.text for entry in store.context(room, 100_900)] == [str(i) for i in range(20, 50)]
    store.prune(100_900 + DAY)
    assert store.context(room, 100_900 + DAY) == []
    store.close()


def test_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIND_ADMIN_USERNAME", " @Lead_PM ")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("GITHUB_APP_ID", "100")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_FILE", "not-read-by-settings.pem")
    monkeypatch.setenv("PROJECT_OPERATOR_ID", "42")
    monkeypatch.delenv("PM_BOT_UPDATE_INTERVAL_MINUTES", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.bind_admin_username == "lead_pm"
    assert settings.pm_bot_update_interval_minutes == 60

    monkeypatch.setenv("PM_BOT_UPDATE_INTERVAL_MINUTES", "15")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.pm_bot_update_interval_minutes == 15

    monkeypatch.setenv("PM_BOT_UPDATE_INTERVAL_MINUTES", "0")
    with pytest.raises(ValidationError, match="pm_bot_update_interval_minutes"):
        Settings(_env_file=None)  # type: ignore[call-arg]
