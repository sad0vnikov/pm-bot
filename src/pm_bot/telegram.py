import json
from pathlib import PurePosixPath
from typing import Any, Literal, cast

import httpx
from pydantic import BaseModel, Field

from pm_bot.domain import Room, ServiceError


class Sender(BaseModel):
    id: int
    is_bot: bool = False
    username: str | None = None


class Chat(BaseModel):
    id: int
    type: str
    username: str | None = None


class Entity(BaseModel):
    type: str
    offset: int
    length: int


class RepliedDocument(BaseModel):
    file_name: str | None = None


class RepliedMessage(BaseModel):
    message_id: int
    text: str | None = None
    caption: str | None = None
    sender: Sender | None = Field(default=None, alias="from")
    document: RepliedDocument | None = None


class Message(RepliedMessage):
    date: int
    chat: Chat
    sender_chat: Chat | None = None
    message_thread_id: int | None = None
    is_topic_message: bool = False
    entities: list[Entity] = Field(default_factory=list)
    reply_to_message: RepliedMessage | None = None

    @property
    def room(self) -> Room:
        return Room(self.chat.id, (self.message_thread_id or 0) if self.is_topic_message else 0)

    @property
    def human(self) -> bool:
        return self.sender is not None and not self.sender.is_bot and self.sender_chat is None

    def addresses(self, bot_username: str) -> bool:
        if not self.text:
            return False
        telegram_text = self.text.encode("utf-16-le")
        return any(
            telegram_text[entity.offset * 2 : (entity.offset + entity.length) * 2]
            .decode("utf-16-le", errors="replace")
            .casefold()
            == "@" + bot_username.casefold()
            for entity in self.entities
            if entity.type == "mention"
        )


class CallbackQuery(BaseModel):
    id: str
    sender: Sender = Field(alias="from")
    data: str | None = None
    message: Message | None = None


class Update(BaseModel):
    update_id: int
    message: Message | None = None
    edited_message: Message | None = None
    callback_query: CallbackQuery | None = None


class TelegramError(ServiceError):
    def __init__(
        self,
        detail: str,
        *,
        retry_after: int | None = None,
        message_unchanged: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(detail)
        self.retry_after = retry_after
        self.message_unchanged = message_unchanged
        self.status_code = status_code


class TelegramAPI:
    def __init__(self, client: httpx.AsyncClient, token: str) -> None:
        self.client = client
        self.base = f"https://api.telegram.org/bot{token}"

    async def call(self, method: str, **kwargs: Any) -> Any:
        try:
            response = await self.client.post(f"{self.base}/{method}", **kwargs)
            data = response.json()
        except (httpx.RequestError, ValueError):
            raise TelegramError(f"Telegram {method}: network or response error") from None
        if not response.is_success or not data.get("ok"):
            after = data.get("parameters", {}).get("retry_after")
            raise TelegramError(
                f"Telegram {method}: HTTP {response.status_code}",
                retry_after=after if isinstance(after, int) else None,
                status_code=response.status_code,
                message_unchanged=response.status_code == 400
                and str(data.get("description", "")).startswith(
                    "Bad Request: message is not modified"
                ),
            )
        return data["result"]

    async def identity(self) -> tuple[int, str]:
        result = await self.call("getMe")
        return int(result["id"]), str(result["username"])

    async def poll(self, offset: int | None) -> list[dict[str, Any]]:
        request: dict[str, Any] = {
            "timeout": 25,
            "allowed_updates": ["message", "edited_message", "callback_query"],
        }
        if offset is not None:
            request["offset"] = offset
        return cast(list[dict[str, Any]], await self.call("getUpdates", json=request, timeout=35))

    @staticmethod
    def destination(room: Room) -> dict[str, int]:
        destination = {"chat_id": room.chat_id}
        if room.thread_id:
            destination["message_thread_id"] = room.thread_id
        return destination

    async def send(self, room: Room, text: str) -> None:
        await self.call(
            "sendMessage",
            json={
                **self.destination(room),
                "text": text[:3900],
                "link_preview_options": {"is_disabled": True},
            },
        )

    async def answer_callback(self, callback_id: str, text: str = "") -> None:
        await self.call(
            "answerCallbackQuery", json={"callback_query_id": callback_id, "text": text[:200]}
        )

    async def edit_caption(self, room: Room, message_id: int, caption: str) -> None:
        try:
            await self.call(
                "editMessageCaption",
                json={
                    "chat_id": room.chat_id,
                    "message_id": message_id,
                    "caption": caption[:1020],
                    "reply_markup": {"inline_keyboard": []},
                },
            )
        except TelegramError as error:
            if not error.message_unchanged:
                raise

    async def document(
        self,
        room: Room,
        path: str,
        content: str,
        mime: Literal["text/markdown", "text/plain"],
        *,
        caption: str | None = None,
        buttons: tuple[tuple[str, str], ...] = (),
    ) -> int:
        data: dict[str, str | int] = {
            **self.destination(room),
            "caption": (caption if caption is not None else path)[:1020],
        }
        if buttons:
            data["reply_markup"] = json.dumps(
                {
                    "inline_keyboard": [
                        [{"text": text, "callback_data": value} for text, value in buttons]
                    ]
                }
            )
        result = await self.call(
            "sendDocument",
            data=data,
            files={"document": (PurePosixPath(path).name, content.encode(), mime)},
        )
        return int(result["message_id"])
