import argparse
import asyncio
import fcntl
import logging
import os
import signal
import time
from pathlib import Path
from typing import BinaryIO

import httpx
import jwt
from openai import AsyncOpenAI
from pydantic import ValidationError

from pm_bot.bot import Bot
from pm_bot.config import Settings
from pm_bot.db import Store
from pm_bot.domain import ServiceError
from pm_bot.github import GitHub
from pm_bot.issue_model import OpenAIIssuePlanner
from pm_bot.issues import IssueSync, process_issues
from pm_bot.model import OpenAIEditor
from pm_bot.telegram import TelegramAPI, TelegramError, Update

log = logging.getLogger(__name__)


async def receive(store: Store, telegram: TelegramAPI) -> None:
    delay = 1
    while True:
        try:
            now = int(time.time())
            updates = await telegram.poll(store.poll_offset(now))
            store.ingest(updates, int(time.time()))
            delay = 1
        except TelegramError as error:
            log.warning("%s", error)
            await asyncio.sleep(error.retry_after or delay)
            delay = min(delay * 2, 60)


async def process(store: Store, bot: Bot) -> None:
    next_cleanup = 0
    while True:
        now = int(time.time())
        if now >= next_cleanup:
            store.prune(now)
            next_cleanup = now + 60

        item = store.next_update()
        if item:
            update_id, payload = item
            try:
                update = Update.model_validate_json(payload)
            except ValidationError:
                log.warning("Invalid Telegram update %s", update_id)
            else:
                await bot.handle(update)
            store.finish_update(update_id)

        operation = store.due_operation(now)
        if operation:
            await bot.resume(operation)

        room = store.due_room(now)
        if room:
            await bot.review(room)
        pull_work = await bot.poll_pulls(int(time.time()))
        if not (item or operation or room or pull_work):
            await asyncio.sleep(0.5)
        else:
            await asyncio.sleep(0)


def stop(*tasks: asyncio.Task[None]) -> None:
    for task in tasks:
        task.cancel()


async def run(settings: Settings, key: bytes) -> None:
    database = settings.pm_bot_database
    store = Store(database, update_interval_minutes=settings.pm_bot_update_interval_minutes)
    try:
        async with (
            httpx.AsyncClient(timeout=15) as web,
            AsyncOpenAI(
                api_key=settings.openai_api_key.get_secret_value(), timeout=45, max_retries=1
            ) as openai,
        ):
            telegram = TelegramAPI(web, settings.telegram_bot_token.get_secret_value())
            telegram_id, username = await telegram.identity()
            github = GitHub(web, settings.github_app_id, key)
            bot = Bot(
                store,
                telegram,
                github,
                OpenAIEditor(openai, settings.openai_model),
                username=username,
                telegram_id=telegram_id,
                project_operator_id=settings.project_operator_id,
                bind_admin_username=settings.bind_admin_username,
            )
            issues = IssueSync(
                store, github, OpenAIIssuePlanner(openai, settings.openai_model), bot.tell
            )
            log.info("PM bot started")
            async with asyncio.TaskGroup() as group:
                receiver = group.create_task(receive(store, telegram))
                worker = group.create_task(process(store, bot))
                issue_worker = group.create_task(process_issues(issues))
                loop = asyncio.get_running_loop()
                for signum in (signal.SIGINT, signal.SIGTERM):
                    loop.add_signal_handler(signum, stop, receiver, worker, issue_worker)
                try:
                    await asyncio.gather(receiver, worker, issue_worker, return_exceptions=True)
                finally:
                    for signum in (signal.SIGINT, signal.SIGTERM):
                        loop.remove_signal_handler(signum)
    finally:
        store.close()


def lock_instance(database: Path) -> BinaryIO:
    lock_path = database.with_name(f"{database.name}.lock")
    handle = lock_path.open("ab")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise
    return handle


def main() -> int:
    parser = argparse.ArgumentParser(description="Telegram bot for project documents")
    parser.add_argument("--check-config", action="store_true", help="check local configuration")
    args = parser.parse_args()
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Telegram includes the bot token in the URL. Keep transport logs disabled.
    for name in ("httpx", "httpcore", "openai"):
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)
    try:
        settings = Settings()  # type: ignore[call-arg]
        key = settings.github_private_key()
        jwt.encode({"iss": str(settings.github_app_id)}, key, algorithm="RS256")
    except ValidationError as error:
        fields = ", ".join(".".join(map(str, issue["loc"])) for issue in error.errors())
        log.error("Check configuration fields: %s", fields)
        return 2
    except OSError:
        log.error("Cannot read the GitHub App key file")
        return 2
    except (jwt.PyJWTError, ValueError):
        log.error("Configure a valid GitHub App RSA private key")
        return 2
    if args.check_config:
        log.info("Required configuration is present")
        return 0
    try:
        with lock_instance(settings.pm_bot_database):
            asyncio.run(run(settings, key))
    except OSError:
        log.error("Cannot lock the database. Check its directory and other bot processes.")
        return 1
    except ServiceError as error:
        log.error("%s", error)
        return 1
    except ExceptionGroup as error:
        log.error(
            "Bot stopped unexpectedly (%s)",
            ", ".join(type(item).__name__ for item in error.exceptions),
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
