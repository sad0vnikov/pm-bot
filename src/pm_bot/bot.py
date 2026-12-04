import logging
import re
import shlex
import time
from collections.abc import Callable
from difflib import unified_diff
from hashlib import sha256
from typing import Literal, Protocol
from uuid import NAMESPACE_OID, uuid5

from pm_bot.db import Store
from pm_bot.domain import (
    DAY,
    MAX_EDIT_BYTES,
    Binding,
    Conflict,
    Decision,
    EditPlan,
    Note,
    Operation,
    Project,
    ReviewPart,
    ReviewWork,
    Room,
    ServiceError,
    UserError,
    apply_edits,
    validate_path,
)
from pm_bot.github import branch_name, repository_name
from pm_bot.model import EditorContextTooLarge
from pm_bot.pulls import PullGitHub, Pulls, retry_delay
from pm_bot.telegram import CallbackQuery, Message, RepliedMessage, TelegramError, Update

log = logging.getLogger(__name__)
ADMIN_COMMANDS = {
    "project_create",
    "project_file_add",
    "project_file_remove",
    "project_issues",
    "project_approval",
}
PROPOSAL_COMMANDS = {"approve", "reject", "resend"}
MAX_ATTEMPTS = 3
MAX_SUMMARY_DIFF_BYTES = 24 * 1024
MAX_SUMMARY_CHARS = 400
SUMMARY = "@summary"


class Messenger(Protocol):
    async def send(self, room: Room, text: str) -> None: ...

    async def answer_callback(self, callback_id: str, text: str = "") -> None: ...

    async def edit_caption(self, room: Room, message_id: int, caption: str) -> None: ...

    async def document(
        self,
        room: Room,
        path: str,
        content: str,
        mime: Literal["text/markdown", "text/plain"],
        *,
        caption: str | None = None,
        buttons: tuple[tuple[str, str], ...] = (),
    ) -> int: ...


class Editor(Protocol):
    async def classify(
        self,
        mode: str,
        request: str,
        notes: list[Note],
        trigger_ids: list[int],
        paths: tuple[str, ...],
    ) -> Decision: ...

    async def edit(
        self, decision: Decision, request: str, notes: list[Note], originals: dict[str, str | None]
    ) -> EditPlan: ...

    async def summarize_changes(self, diff: str) -> str: ...


def operation_id(*parts: str | int) -> str:
    return uuid5(NAMESPACE_OID, "/".join(str(part) for part in parts)).hex


def parse_command(text: str, bot_username: str) -> tuple[str | None, str]:
    match = re.fullmatch(r"/(\w{1,32})(?:@(\w+))?(?:\s+([\s\S]*))?", text)
    if not match:
        return None, text
    command, to, args = match.groups()
    if to and to.casefold() != bot_username.casefold():
        return "", ""
    return command.casefold(), (args or "").strip()


def request_from(message: Message, text: str) -> str:
    reply = message.reply_to_message
    if reply and (reply.text or reply.caption):
        instruction = text or "Обнови проектные документы по сообщению ниже."
        return f"{instruction}\n\nСообщение, на которое ответили:\n{reply.text or reply.caption}"
    return text


def transcript_sources(room: Room, op: Operation) -> str:
    source_ids = list(op.sources)[:5]
    chat_id = str(room.chat_id)
    if chat_id.startswith("-100"):
        return "\n".join(f"https://t.me/c/{chat_id[4:]}/{item}" for item in source_ids)
    return ", ".join(f"#{item}" for item in source_ids)


class Bot:
    def __init__(
        self,
        store: Store,
        messenger: Messenger,
        documents: PullGitHub,
        editor: Editor,
        *,
        username: str,
        telegram_id: int,
        project_operator_id: int,
        bind_admin_username: str,
        clock: Callable[[], int] = lambda: int(time.time()),
    ) -> None:
        self.store = store
        self.messenger = messenger
        self.documents = documents
        self.pulls = Pulls(store, documents)
        self.editor = editor
        self.username = username
        self.telegram_id = telegram_id
        self.project_operator_id = project_operator_id
        self.bind_admin_username = bind_admin_username
        self.now = clock

    async def tell(self, room: Room, text: str) -> None:
        try:
            await self.messenger.send(room, text)
        except ServiceError:
            log.warning("Telegram text delivery failed")

    async def handle(self, update: Update) -> None:
        if update.callback_query is not None:
            await self.handle_callback(update.callback_query)
            return
        message = update.message or update.edited_message
        if message is None or not message.text or not message.human:
            return
        edited = update.message is None
        if edited and message.chat.type in {"group", "supergroup"}:
            self.store.invalidate_source(message.room, message.message_id, update.update_id)
        if message.date <= self.now() - DAY:
            return
        try:
            await self._route(message, update.update_id, edited=edited)
        except (UserError, ServiceError) as error:
            await self.tell(message.room, str(error))

    async def answer_callback(self, callback_id: str, text: str = "") -> None:
        try:
            await self.messenger.answer_callback(callback_id, text)
        except ServiceError:
            log.warning("Telegram callback answer failed")

    async def handle_callback(self, callback: CallbackQuery) -> None:
        message = callback.message
        command, _, proposal_id = (callback.data or "").partition(":")
        if (
            command not in {"approve", "reject"}
            or callback.sender.is_bot
            or message is None
            or message.date == 0
            or message.chat.type not in {"group", "supergroup"}
            or not proposal_id
            or self.proposal_id_from_message(message.room, message) != proposal_id
        ):
            await self.answer_callback(callback.id, "Кнопка больше недоступна.")
            return
        binding = self.store.binding(message.room)
        if binding is None:
            await self.answer_callback(callback.id, "Этот чат больше не привязан к проекту.")
            return
        try:
            await self.proposal_command(
                binding,
                command,
                proposal_id,
                message_id=message.message_id,
                callback_id=callback.id,
            )
        except (UserError, ServiceError) as error:
            await self.answer_callback(callback.id, str(error))

    async def _route(self, message: Message, version: int, *, edited: bool) -> None:
        sender = message.sender
        assert sender is not None
        text = (message.text or "").strip()
        command, args = parse_command(text, self.username)
        room = message.room
        if message.chat.type == "private":
            if edited:
                return
            if command in {"start", "help"}:
                await self.tell(
                    room,
                    "В группе используйте /update для правки документов. "
                    "Команда /review проверяет недавнюю переписку. "
                    "Оператор настраивает проект командами /project_create, "
                    "/project_file_add, /project_file_remove, /project_approval и /project_issues. "
                    "Для ручной сверки используйте /project_issues <проект> sync.",
                )
            elif command in ADMIN_COMMANDS:
                if sender.id != self.project_operator_id:
                    raise UserError("Эта команда доступна оператору проектов.")
                await self.manage_project(room, command, args)
            return
        if message.chat.type not in {"group", "supergroup"}:
            return
        if command in {"bind", "unbind"} and not edited:
            allowed = self.bind_admin_username
            if not allowed or (sender.username or "").casefold() != allowed:
                raise UserError("Эта команда доступна пользователю, указанному в настройках бота.")
            await self.manage_binding(room, command, args)
            return
        if command in {"start", "help"} and not edited:
            await self.tell(
                room,
                "Используйте /update <правка> или ответьте на сообщение командой /update. "
                "Команда /review проверяет недавнюю переписку в этой теме. "
                "Правки попадают в GitHub PR. После его слияния в этой теме появится дифф. "
                "Если в проекте включено согласование, нажмите ✅ или ❌ на предложении.",
            )
            return
        binding = self.store.binding(room)
        if binding is None:
            if command in {"update", "review", *PROPOSAL_COMMANDS} and not edited:
                raise UserError("Этот чат ещё не привязан к проекту.")
            return
        if command == "review" and not edited:
            if args:
                raise UserError("Используйте /review без параметров.")
            if not binding.project.paths:
                raise UserError("Добавьте разрешённые Markdown-файлы в настройки проекта.")
            await self.review(room, manual=True)
            return
        if command in PROPOSAL_COMMANDS and not edited:
            reply = message.reply_to_message
            replied_proposal = self.proposal_id_from_message(room, reply)
            if command == "approve" and not args:
                if replied_proposal is None:
                    raise UserError(
                        "Ответьте /approve на сообщение бота с .diff или отправьте /approve <id>."
                    )
                args = replied_proposal
            message_id = reply.message_id if reply and replied_proposal == args else None
            await self.proposal_command(binding, command, args, message_id=message_id)
            return

        explicit = command == "update" or (command is None and message.addresses(self.username))
        if explicit:
            instruction = args if command == "update" else text
            request = request_from(message, instruction)
        elif command is None:
            request = text
        elif edited:
            self.store.remember(
                room, Note(message.message_id, text, version, message.date, None, sender.id)
            )
            return
        else:
            return
        self.store.remember(
            room,
            Note(
                message.message_id,
                request,
                version,
                message.date,
                None if explicit else self.now(),
                sender.id,
            ),
        )
        if explicit and not edited:
            if (not args and command == "update" and not request) or (
                request.casefold() == "@" + self.username.casefold()
            ):
                raise UserError("Напишите, что обновить, или ответьте на нужное сообщение.")
            await self.explicit(binding, message.message_id)

    async def manage_project(self, room: Room, command: str, args: str) -> None:
        try:
            parts = shlex.split(args)
        except ValueError:
            raise UserError("Проверьте кавычки в команде.") from None
        if command == "project_create":
            if len(parts) != 3 or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", parts[0]):
                raise UserError("/project_create <проект латиницей> <owner/repo> <ветка>")
            slug, repository, branch = parts
            if self.store.project(slug):
                raise UserError("Проект с таким именем уже существует.")
            await self.documents.head(
                Project(slug, repository_name(repository), branch_name(branch), ())
            )
            self.store.create_project(slug, repository, branch)
            await self.tell(room, f"Проект {slug} создан. Добавьте файлы через /project_file_add.")
            return
        if command == "project_approval":
            if len(parts) not in {1, 2} or (len(parts) == 2 and parts[1] not in {"on", "off"}):
                raise UserError("Используйте /project_approval <проект> [on|off].")
            project = self.store.project(parts[0])
            if project is None:
                raise UserError("Проект с таким именем не найден.")
            enabled = project.approval_required
            if len(parts) == 2:
                enabled = parts[1] == "on"
                self.store.set_approval_required(project.slug, enabled)
            status = "включено" if enabled else "выключено"
            await self.tell(
                room, f"Согласование правок в чате для проекта {project.slug} {status}."
            )
            return
        if command == "project_issues":
            if len(parts) not in {1, 2} or (
                len(parts) == 2 and parts[1] not in {"on", "off", "sync"}
            ):
                raise UserError("Используйте /project_issues <проект> [on|off|sync].")
            project = self.store.project(parts[0])
            if project is None:
                raise UserError("Проект с таким именем не найден.")
            if len(parts) == 2 and parts[1] == "sync":
                if not project.paths:
                    raise UserError("Добавьте разрешённые Markdown-файлы в настройки проекта.")
                if not self.store.enqueue_issue_sync(project.slug, room, self.now()):
                    raise UserError(
                        f"Включите синхронизацию командой /project_issues {project.slug} on."
                    )
                await self.tell(
                    room,
                    f"Запрос на синхронизацию GitHub Issues для проекта {project.slug} принят. "
                    "Сообщу результат здесь.",
                )
                return
            enabled = project.issues_enabled
            if len(parts) == 2:
                enabled = parts[1] == "on"
                self.store.set_issues_enabled(project.slug, enabled)
            status = "включена" if enabled else "выключена"
            await self.tell(
                room, f"Синхронизация GitHub Issues для проекта {project.slug} {status}."
            )
            return
        if len(parts) != 2:
            raise UserError(f"/{command} <проект> <путь к .md>")
        slug, path = parts
        project = self.store.project(slug)
        if project is None:
            raise UserError("Проект с таким именем не найден.")
        path = validate_path(path)
        adding = command == "project_file_add"
        if adding:
            await self.documents.read(project, await self.documents.head(project), [path])
        self.store.set_file(slug, path, adding)
        action = "разрешён для правки" if adding else "удалён из списка разрешённых"
        await self.tell(room, f"{path} {action} в проекте {slug}.")

    async def manage_binding(self, room: Room, command: str, args: str) -> None:
        if command == "unbind":
            if args:
                raise UserError("Используйте /unbind без параметров.")
            outcome = self.store.unbind(room.chat_id)
            await self.tell(room, "Чат отвязан." if outcome else "У чата нет привязки.")
            return
        if self.store.project(args) is None:
            raise UserError("Используйте /bind <существующий проект>.")
        if not self.store.bind(room.chat_id, args):
            raise UserError("У чата уже есть проект. Снимите текущую привязку через /unbind.")
        await self.tell(room, f"Чат привязан к проекту {args}.")

    async def explicit(self, binding: Binding, message_id: int) -> None:
        op_id = operation_id(binding.id, "explicit", message_id)
        if self.store.operation(op_id):
            return
        op = await self.prepare(binding, op_id, "explicit", [message_id])
        if op:
            self.store.save(op)
            if op.status == "pending":
                await self.announce(op, binding.project)
            else:
                await self.advance(op, binding)

    async def review(self, room: Room, *, manual: bool = False) -> None:
        now = self.now()
        binding = self.store.binding(room)
        work = self.store.review_work(room)
        if work and (binding is None or work.binding_id != binding.id):
            self.store.save_review_step(room, None)
            work = None
        if not binding or not binding.project.paths:
            queued = self.store.review_message_ids(room, now, include_paused=False)
            self.store.save_review_step(room, None, consumed=queued)
            return
        if work and manual:
            await self.tell(room, "Разбор переписки уже идёт.")
            return
        if work is None:
            since = now - self.store.update_interval_seconds if manual else None
            ids = self.store.review_message_ids(room, now, since=since, include_paused=manual)
            if not ids:
                if manual:
                    await self.tell(room, "За этот интервал я не получила сообщений для разбора.")
                return
            work = ReviewWork(
                binding_id=binding.id, manual=manual, parts=[ReviewPart(ids=ids, ready_at=now)]
            )
            self.store.save_review_step(room, work)

        index = next((i for i, part in enumerate(work.parts) if part.ready_at <= now), None)
        if index is None:
            return
        part = work.parts.pop(index)
        await self.review_part(binding, work, part, index, now)
        if not work.parts:
            await self.report_review(room, work)

    async def review_part(
        self, binding: Binding, work: ReviewWork, part: ReviewPart, index: int, now: int
    ) -> None:
        room = binding.room
        ids = set(part.ids)
        include_ids = part.ids if part.previous_id is None else [part.previous_id, *part.ids]
        notes = self.store.context(room, now, through=part.ids[-1], include_ids=include_ids)
        triggers = [
            note
            for note in notes
            if note.message_id in ids and (work.manual or note.queued_at is not None)
        ]
        if not triggers:
            self.store.save_review_step(room, work)
            return
        part.ids = [note.message_id for note in triggers]
        required_ids = set(part.ids)
        if part.previous_id is not None:
            required_ids.add(part.previous_id)
        context_ids = [note.message_id for note in notes if note.message_id not in required_ids]
        extra_ids = context_ids[max(0, len(context_ids) - part.context_limit) :]
        kept_ids = required_ids | set(extra_ids)
        notes = [note for note in notes if note.message_id in kept_ids]

        try:
            proposal, existing = await self.prepare_review(binding, part.ids, notes)
        except EditorContextTooLarge:
            if extra_ids:
                part.context_limit = len(extra_ids) // 2
                work.parts.insert(index, part)
            elif len(part.ids) > 1:
                self.split_review_part(work, part, index)
            elif any(note.message_id == part.previous_id for note in notes):
                part.previous_id = None
                work.parts.insert(index, part)
            else:
                work.too_large += 1
                self.store.save_review_step(room, work, paused=triggers)
                return
            self.store.save_review_step(room, work)
        except UserError as error:
            if len(part.ids) > 1:
                self.split_review_part(work, part, index)
                self.store.save_review_step(room, work)
            else:
                self.retry_review_part(room, work, part, triggers, error)
        except ServiceError as error:
            self.retry_review_part(room, work, part, triggers, error)
        else:
            work.made_proposal |= proposal is not None
            work.had_proposal |= existing
            self.store.save_review_step(room, work, proposal=proposal, consumed=part.ids)

    @staticmethod
    def split_review_part(work: ReviewWork, part: ReviewPart, index: int) -> None:
        middle = len(part.ids) // 2
        left, right = part.ids[:middle], part.ids[middle:]
        work.parts[index:index] = [
            ReviewPart(
                ids=left, context_limit=0, previous_id=part.previous_id, ready_at=part.ready_at
            ),
            ReviewPart(ids=right, context_limit=0, previous_id=left[-1], ready_at=part.ready_at),
        ]

    def retry_review_part(
        self,
        room: Room,
        work: ReviewWork,
        part: ReviewPart,
        triggers: list[Note],
        error: UserError | ServiceError,
    ) -> None:
        part.attempts += 1
        if part.attempts < MAX_ATTEMPTS:
            part.ready_at = self.now() + 60
            work.parts.append(part)
            self.store.save_review_step(room, work)
        else:
            work.problem = work.problem or str(error)
            self.store.save_review_step(room, work, paused=triggers)

    async def report_review(self, room: Room, work: ReviewWork) -> None:
        if work.problem:
            await self.tell(room, work.problem)
        if work.too_large:
            await self.tell(
                room, f"Лимит контекста модели помешал разобрать сообщения — {work.too_large}."
            )
        if work.manual and not (work.made_proposal or work.problem or work.too_large):
            if work.had_proposal:
                await self.tell(room, "По этой переписке уже подготовлено предложение.")
            else:
                await self.tell(room, "В недавней переписке я не нашла правок для документов.")

    async def prepare_review(
        self, binding: Binding, trigger_ids: list[int], notes: list[Note]
    ) -> tuple[Operation | None, bool]:
        pending_ids = set(trigger_ids)
        fingerprint = ",".join(
            f"{note.message_id}:{note.version}" for note in notes if note.message_id in pending_ids
        )
        op_id = operation_id(binding.id, "proactive", binding.room.thread_id, fingerprint)
        if self.store.operation(op_id) is not None:
            return None, True
        return await self.prepare(binding, op_id, "proactive", trigger_ids, notes=notes), False

    async def prepare(
        self,
        binding: Binding,
        op_id: str,
        kind: Literal["explicit", "proactive"],
        trigger_ids: list[int],
        revisions: int = 0,
        *,
        notes: list[Note] | None = None,
    ) -> Operation | None:
        room, project = binding.room, binding.project
        if not project.paths:
            if kind == "explicit":
                await self.tell(room, "Добавьте разрешённые Markdown-файлы в настройки проекта.")
            return None
        if notes is None:
            notes = self.store.context(
                room, self.now(), through=max(trigger_ids), include_ids=trigger_ids
            )
        by_id = {note.message_id: note for note in notes}
        if kind == "explicit" and trigger_ids[0] not in by_id:
            return None
        request = by_id[trigger_ids[0]].text if kind == "explicit" else ""
        decision = await self.editor.classify(kind, request, notes, trigger_ids, project.paths)
        if decision.action != "change":
            if kind == "explicit":
                explanation = decision.explanation.strip() or "Уточните, что изменить в документах."
                if decision.action == "clarify":
                    explanation += "\nОтветьте через /update и добавьте уточнение."
                await self.tell(room, explanation)
            return None
        if not decision.paths or not set(decision.paths).issubset(project.paths):
            raise UserError("Правка выходит за список разрешённых файлов проекта.")
        evidence = set(decision.source_ids)
        if not evidence.issubset(by_id) or (
            kind == "proactive" and not evidence.intersection(trigger_ids)
        ):
            raise UserError("В переписке не удалось подтвердить основание для правки.")
        if kind == "explicit":
            evidence.add(trigger_ids[0])
        base = await self.pulls.snapshot(project, self.now())
        originals = await self.documents.read(project, base, list(dict.fromkeys(decision.paths)))
        if sum(len(text.encode()) for text in originals.values() if text) > MAX_EDIT_BYTES:
            raise UserError(
                "Запрос охватывает слишком много текста. Разделите его на несколько правок."
            )
        plan = await self.editor.edit(decision, request, notes, originals)
        changes = apply_edits(plan, originals)
        if not changes:
            if kind == "explicit":
                await self.tell(room, "Документы не изменились. " + plan.explanation.strip())
            return None
        now = self.now()
        return Operation(
            id=op_id,
            chat_id=room.chat_id,
            thread_id=room.thread_id,
            binding_id=binding.id,
            created_at=now,
            kind=kind,
            status="pending" if project.approval_required else "committing",
            next_at=now,
            base=base,
            explanation=plan.explanation.strip() or decision.explanation.strip(),
            paths=list(changes),
            changes=changes,
            hashes={path: sha256(value.encode()).hexdigest() for path, value in changes.items()},
            sources={item: by_id[item].version for item in evidence},
            trigger_ids=trigger_ids,
            revisions=revisions,
            via_pull=True,
            approval_required=project.approval_required,
            originals={path: originals[path] for path in changes},
        )

    def proposal_id_from_message(self, room: Room, message: RepliedMessage | None) -> str | None:
        if message is None or message.message_id <= 0:
            return None
        proposal_id = self.store.proposal_id_for_message(room, message.message_id)
        if proposal_id is not None:
            return proposal_id

        # Older announcements have no stored Telegram message ID.
        if (
            message.sender is None
            or message.sender.id != self.telegram_id
            or message.document is None
        ):
            return None
        headline = (message.caption or "").partition("\n")[0]
        match = re.fullmatch(r"Предложение ([0-9a-f]{32})", headline)
        if match and message.document.file_name == f"{match[1]}.diff":
            return match[1]
        return None

    async def proposal_command(
        self,
        binding: Binding,
        command: str,
        args: str,
        *,
        message_id: int | None = None,
        callback_id: str | None = None,
    ) -> None:
        op = self.store.operation(args)
        if op is None or op.room != binding.room or op.binding_id != binding.id:
            raise UserError("Операция с таким ID не найдена в этой теме.")
        if command == "resend":
            if op.via_pull:
                if op.status != "committed":
                    raise UserError("Правка ещё не вошла в слитый PR.")
                if not set(op.paths).issubset(binding.project.paths):
                    raise UserError("Список разрешённых файлов изменился.")
            elif op.status == "uncertain":
                if not await self.reconcile_uncertain(op, binding.project):
                    raise UserError(f"GitHub пока не подтвердил запись {op.id}.")
            elif op.status != "committed":
                raise UserError("Этот коммит ещё не подтверждён.")
            else:
                await self.notify_commit(op, binding.project)
            await self.send_files(op, binding.project)
            return
        if (
            not op.via_pull
            or not binding.project.approval_required
            or op.status != "pending"
            or self.now() - op.created_at >= DAY
        ):
            raise UserError("Предложение уже закрыто или срок его действия истёк.")
        if message_id is not None:
            self.store.link_proposal_message(op, message_id)
        if command == "reject":
            self.close(op)
            if callback_id is not None:
                await self.answer_callback(callback_id)
            try:
                await self.publish_status(op, f"❌ Предложение {op.id} отклонено.")
            except ServiceError:
                log.warning("Rejection notice failed for operation %s", op.id)
            return
        if self.store.source_changed(op):
            self.close(op)
            raise UserError(
                "Исходное сообщение изменилось или вышло из контекста. Используйте /update."
            )
        op.status = "committing"
        op.attempts = 0
        op.next_at = self.now()
        self.store.save(op)
        if callback_id is not None:
            await self.answer_callback(callback_id)
        try:
            await self.publish_status(op, "Правка согласована. Бот добавит её в PR.")
        except ServiceError:
            log.warning("Approval notice failed for operation %s", op.id)
        await self.advance(op, binding)

    def close(self, op: Operation, *, uncertain: bool = False) -> None:
        op.status = "uncertain" if uncertain else "closed"
        op.next_at = None
        op.changes = {}
        op.originals = {}
        self.store.save(op)

    async def resume(self, op: Operation) -> None:
        binding = self.store.binding(op.room)
        if not binding or op.binding_id != binding.id:
            self.close(op)
            return
        if not set(op.paths).issubset(binding.project.paths):
            if op.status == "committed":
                op.next_at = None
                self.store.save(op)
            else:
                self.close(op)
            await self.tell(op.room, "Список разрешённых файлов изменился. Используйте /update.")
            return
        if op.status == "committing":
            await self.advance(op, binding)
        elif op.status == "replan":
            if op.via_pull:
                await self.replan(op, binding)
            else:
                self.close(op)
                await self.tell(op.room, "Старая правка не была записана. Используйте /update.")
        elif op.status == "committed":
            if op.via_pull:
                op.next_at = None
                self.store.save(op)
            else:
                await self.notify_commit(op, binding.project)
        elif op.status == "pending":
            await self.announce(op, binding.project)

    async def announce(self, op: Operation, project: Project) -> None:
        op.attempts += 1
        op.next_at = self.now() + 30 if op.attempts < MAX_ATTEMPTS else None
        self.store.save(op)
        try:
            originals = op.originals
            diff = "\n".join(
                line
                for path, content in op.changes.items()
                for line in unified_diff(
                    (originals[path] or "").splitlines(),
                    content.splitlines(),
                    fromfile=path if originals[path] is not None else "/dev/null",
                    tofile=path,
                    lineterm="",
                )
            )
            summary = (
                f"Предложение {op.id}\n{op.explanation[:350]}\n"
                f"Сообщения с решением\n{transcript_sources(op.room, op)}\n"
                "Нажмите ✅, чтобы принять предложение, или ❌, чтобы отклонить.\n"
                "Для подтверждения можно также ответить /approve."
            )
            message_id = await self.messenger.document(
                op.room,
                f"{op.id}.diff",
                diff + "\n",
                "text/plain",
                caption=summary,
                buttons=(("✅", f"approve:{op.id}"), ("❌", f"reject:{op.id}")),
            )
        except (ServiceError, UserError):
            log.warning("Proposal delivery failed for %s", op.id)
        else:
            if message_id > 0:
                self.store.link_proposal_message(op, message_id)
            op.next_at = None
            self.store.save(op)

    async def advance(self, op: Operation, binding: Binding) -> None:
        project = binding.project
        if not set(op.paths).issubset(project.paths):
            self.close(op)
            await self.tell(op.room, "Список разрешённых файлов изменился. Используйте /update.")
            return
        if not op.via_pull:
            await self.finish_legacy_operation(op, project)
            return
        try:
            await self.pulls.publish(op, project, self.now())
        except Conflict:
            current = self.store.operation(op.id)
            if current is not None and current.status == "committing":
                await self.mark_conflict(current, binding)
        except UserError as error:
            current = self.store.operation(op.id)
            if current is not None and current.status == "committing":
                self.close(current)
                await self.tell(current.room, str(error))
        except ServiceError as error:
            current = self.store.operation(op.id)
            if current is None or current.status != "committing":
                return
            if current.failures == 0:
                log.warning("Staging operation %s: %s", current.id, error)
            current.next_at = self.now() + retry_delay(current.failures, error)
            current.failures += 1
            self.store.save(current)

    async def finish_legacy_operation(self, op: Operation, project: Project) -> None:
        if op.attempts:
            try:
                if await self.reconcile_uncertain(op, project):
                    return
                lookup = await self.documents.lookup(project, op.base, op.id)
            except (ServiceError, UserError):
                await self.defer_recovery(op)
                return
            if lookup.commit or not lookup.base_reached:
                await self.uncertain(op)
                return
        self.close(op)
        await self.tell(op.room, "Старая правка не была записана. Используйте /update.")

    async def defer_recovery(self, op: Operation) -> None:
        if op.attempts >= MAX_ATTEMPTS:
            await self.uncertain(op)
            return
        op.attempts += 1
        op.next_at = self.now() + 10 * op.attempts
        self.store.save(op)

    async def uncertain(self, op: Operation) -> None:
        self.close(op, uncertain=True)
        await self.tell(
            op.room,
            f"GitHub не подтвердил результат записи {op.id}. "
            f"Команда /resend {op.id} проверит наличие коммита ещё раз.",
        )

    async def reconcile_uncertain(self, op: Operation, project: Project) -> bool:
        if not set(op.paths).issubset(project.paths):
            raise UserError("Список разрешённых файлов изменился.")
        lookup = await self.documents.lookup(project, op.base, op.id)
        if not lookup.commit:
            return False
        contents = await self.documents.read(project, lookup.commit, op.paths)
        if any(
            text is None or sha256(text.encode()).hexdigest() != op.hashes[path]
            for path, text in contents.items()
        ):
            return False
        await self.record_commit(op, project, lookup.commit, recovery_head=lookup.head)
        return True

    async def mark_conflict(self, op: Operation, binding: Binding) -> None:
        if op.revisions >= MAX_ATTEMPTS:
            self.close(op)
            await self.tell(op.room, "Ветка GitHub снова изменилась. Повторите /update.")
            return
        op.status = "replan"
        op.next_at = self.now()
        self.store.save(op)
        await self.replan(op, binding)

    async def replan(self, op: Operation, binding: Binding) -> None:
        if self.store.source_changed(op):
            self.close(op)
            await self.tell(op.room, "Исходное сообщение изменилось. Используйте /update.")
            return
        replacement_id = operation_id(op.id, "replan") if op.approval_required else op.id
        try:
            replacement = self.store.operation(replacement_id) if replacement_id != op.id else None
            if replacement is None:
                replacement = await self.prepare_replacement(binding, replacement_id, op)
            if replacement is None or replacement_id != op.id:
                op.status, op.next_at = "closed", None
                op.changes, op.originals = {}, {}
                self.store.replace_pull_operation(op, replacement)
            elif replacement is not None:
                self.store.save(replacement)
            if op.approval_required:
                explanation = (
                    "Предложение пересмотрено. Подтвердите обновлённую версию."
                    if replacement is not None and replacement.status == "pending"
                    else "Ветка изменилась. Предложение закрыто."
                )
                await self.publish_status(op, explanation)
        except (UserError, ServiceError) as error:
            current = self.store.operation(op.id)
            if current is not None and current.status == "replan":
                if isinstance(error, UserError):
                    self.close(current)
                    await self.tell(current.room, str(error))
                else:
                    current.next_at = self.now() + retry_delay(current.failures, error)
                    current.failures += 1
                    self.store.save(current)
            else:
                log.warning("Proposal status update failed for operation %s", op.id)

    async def prepare_replacement(
        self, binding: Binding, replacement_id: str, op: Operation
    ) -> Operation | None:
        if op.kind != "proactive":
            return await self.prepare(
                binding, replacement_id, op.kind, op.trigger_ids, op.revisions + 1
            )
        required_ids = set(op.trigger_ids) | op.sources.keys()
        notes = self.store.context(
            op.room, self.now(), through=max(op.trigger_ids), include_ids=sorted(required_ids)
        )
        try:
            return await self.prepare(
                binding, replacement_id, op.kind, op.trigger_ids, op.revisions + 1, notes=notes
            )
        except EditorContextTooLarge:
            selected = [note for note in notes if note.message_id in required_ids]
            if len(selected) == len(notes):
                raise
            return await self.prepare(
                binding, replacement_id, op.kind, op.trigger_ids, op.revisions + 1, notes=selected
            )

    async def record_commit(
        self, op: Operation, project: Project, sha: str, *, recovery_head: str | None = None
    ) -> None:
        op.status = "committed"
        op.commit = sha
        op.changes = {}
        op.next_at = self.now()
        self.store.save_committed(op, project, self.now(), recovery_head=recovery_head)
        await self.notify_commit(op, project)

    async def publish_status(self, op: Operation, text: str) -> None:
        edited = False
        for message_id in self.store.proposal_message_ids(op):
            try:
                await self.messenger.edit_caption(op.room, message_id, text)
            except ServiceError:
                log.warning("Proposal message update failed for operation %s", op.id)
            else:
                edited = True
        if not edited:
            await self.messenger.send(op.room, text)

    async def notify_commit(self, op: Operation, project: Project) -> None:
        if not set(op.paths).issubset(project.paths):
            raise UserError("Список разрешённых файлов изменился.")
        assert op.commit is not None
        if op.next_at is not None:
            op.next_at = None
            self.store.save(op)
        if SUMMARY in op.sent:
            return

        commit_url = f"https://github.com/{project.repository}/commit/{op.commit}"
        instructions = f"Чтобы получить файлы, отправьте /resend {op.id}."
        text = f"Документы обновлены\n{op.explanation[:650]}\n{commit_url}\n{instructions}"
        try:
            if op.kind == "proactive":
                await self.publish_status(op, f"✅ {text}")
            else:
                await self.messenger.send(op.room, text)
        except ServiceError:
            log.warning("Commit notice failed for operation %s", op.id)
            await self.tell(op.room, f"Коммит записан.\n{commit_url}\n{instructions}")
        else:
            op.sent.append(SUMMARY)
            self.store.save(op)

    async def send_files(self, op: Operation, project: Project) -> None:
        assert op.commit is not None
        pending_paths = [path for path in op.paths if path not in op.sent]
        if not pending_paths:
            op.sent = [part for part in op.sent if part == SUMMARY]
            self.store.save(op)
            pending_paths = op.paths
        try:
            contents = await self.documents.read(project, op.commit, pending_paths)
            for path in pending_paths:
                content = contents.get(path)
                if content is None:
                    raise ServiceError("GitHub: файл в сохранённом коммите не найден.")
                await self.messenger.document(op.room, path, content, "text/markdown")
                op.sent.append(path)
                self.store.save(op)
        except (ServiceError, UserError):
            log.warning("Document delivery failed for operation %s", op.id)
            commit_url = f"https://github.com/{project.repository}/commit/{op.commit}"
            await self.tell(
                op.room,
                f"Отправка файлов прервалась. Повторите /resend {op.id}.\n{commit_url}",
            )

    async def poll_pulls(self, now: int) -> bool:
        pull = self.store.due_pull(now)
        if pull is not None:
            await self.pulls.poll(pull, now)
        notice = self.store.due_pull_notice(now)
        if notice is not None:
            binding = self.store.binding(notice.room)
            if (
                binding is None
                or binding.id != notice.binding_id
                or not set(notice.paths).issubset(binding.project.paths)
            ):
                self.store.finish_pull_notice(notice)
            else:
                summary = notice.summary
                if summary is None and len(notice.diff.encode()) <= MAX_SUMMARY_DIFF_BYTES:
                    try:
                        summary = await self.editor.summarize_changes(notice.diff)
                    except ServiceError:
                        log.warning("Pull notification summary unavailable for %s", notice.pull_id)
                header, _, fallback = notice.caption.partition("\n\n")
                header = header.partition("\nФайлы из коммитов\n")[0]
                text = summary or fallback or "Саммари недоступно. Правки в приложенном диффе."
                if len(text) > MAX_SUMMARY_CHARS:
                    text = text[: MAX_SUMMARY_CHARS - 1].rstrip() + "…"
                try:
                    await self.messenger.document(
                        notice.room,
                        notice.filename,
                        notice.diff,
                        "text/plain",
                        caption=f"{header}\n\n{text}",
                    )
                except ServiceError as error:
                    if isinstance(error, TelegramError) and error.status_code in {400, 403, 404}:
                        self.store.finish_pull_notice(notice)
                        log.warning(
                            "Pull notification destination unavailable for %s", notice.pull_id
                        )
                    else:
                        wait = retry_delay(notice.attempts, error)
                        if isinstance(error, TelegramError):
                            wait = max(wait, error.retry_after or 0)
                        self.store.finish_pull_notice(notice, self.now() + wait, summary=summary)
                else:
                    self.store.finish_pull_notice(notice)
        return pull is not None or notice is not None
