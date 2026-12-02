import base64
import re
from pathlib import Path

from pydantic import Field, PositiveInt, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from pm_bot.domain import DAY, DEFAULT_UPDATE_INTERVAL_MINUTES


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", hide_input_in_errors=True)

    telegram_bot_token: SecretStr
    openai_api_key: SecretStr
    openai_model: str
    github_app_id: PositiveInt
    github_app_private_key_file: Path | None = None
    github_app_private_key_base64: SecretStr | None = None
    project_operator_id: PositiveInt
    bind_admin_username: str = ""
    pm_bot_database: Path = Path("bot.sqlite3")
    pm_bot_update_interval_minutes: int = Field(
        default=DEFAULT_UPDATE_INTERVAL_MINUTES, gt=0, lt=DAY // 60
    )

    @field_validator("bind_admin_username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        value = value.strip().removeprefix("@").casefold()
        if value and not re.fullmatch(r"[a-z0-9_]{1,32}", value):
            raise ValueError("use a Telegram @username")
        return value

    @field_validator("telegram_bot_token", "openai_api_key")
    @classmethod
    def require_secret(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("value is required")
        return value

    @field_validator("openai_model")
    @classmethod
    def require_model(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model is required")
        return value.strip()

    def github_private_key(self) -> bytes:
        if self.github_app_private_key_base64 is not None:
            value = self.github_app_private_key_base64.get_secret_value().strip()
            if value:
                return base64.b64decode(value, validate=True)
        if self.github_app_private_key_file is not None:
            return self.github_app_private_key_file.read_bytes()
        raise ValueError("provide a GitHub App RSA private key")
