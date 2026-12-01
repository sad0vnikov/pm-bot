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


class RepliedMessage(BaseModel):
    message_id: int
    text: str | None = None
    caption: str | None = None


class Message(BaseModel):
    message_id: int
    date: int
    chat: Chat
    sender: Sender | None = Field(default=None, alias="from")
    sender_chat: Chat | None = None
    message_thread_id: int | None = None
    is_topic_message: bool = False
    text: str | None = None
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


class Update(BaseModel):
    update_id: int
    message: Message | None = None
    edited_message: Message | None = None


class TelegramError(ServiceError):
    def __init__(self, detail: str, *, retry_after: int | None = None) -> None:
        super().__init__(detail)
        self.retry_after = retry_after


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
            )
        return data["result"]

    async def username(self) -> str:
        result = await self.call("getMe")
        return str(result["username"])

    async def poll(self, offset: int | None) -> list[dict[str, Any]]:
        request: dict[str, Any] = {"timeout": 25, "allowed_updates": ["message", "edited_message"]}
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

    async def document(
        self,
        room: Room,
        path: str,
        content: str,
        mime: Literal["text/markdown", "text/plain"],
        *,
        caption: str | None = None,
    ) -> None:
        await self.call(
            "sendDocument",
            data={
                **self.destination(room),
                "caption": (caption if caption is not None else path)[:1020],
            },
            files={"document": (PurePosixPath(path).name, content.encode(), mime)},
        )
