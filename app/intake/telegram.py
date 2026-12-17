import logging
import os
import re
from asyncio import run, sleep, timeout, to_thread
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import asyncpg
import httpx

from app.notes.audio import MAX_AUDIO_BYTES
from app.notes.images import MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, decode_photo
from app.notes.models import NoteInput
from app.storage.postgres import Postgres, open_postgres

logger = logging.getLogger(__name__)
HELP = (
    "Send text, a link, a photo, an audio file or a voice message. "
    "Use /search <query> to find notes."
)
HEARTBEAT = Path("/tmp/pka-telegram-heartbeat")


class TelegramError(Exception):
    def __init__(self, status_code: int | None = None):
        self.status_code = status_code


class TelegramProtocolError(TelegramError):
    pass


class TelegramFileRejected(ValueError):
    pass


def healthcheck() -> int:
    try:
        last_progress = datetime.fromtimestamp(HEARTBEAT.stat().st_mtime, UTC)
    except FileNotFoundError:
        print("Telegram capture has not completed a poll or handled an update yet.")
        return 1

    stalled = (datetime.now(UTC) - last_progress).total_seconds() >= 90
    status = "stalled" if stalled else "healthy"
    print(f"Telegram capture {status}. Last progress: {last_progress.isoformat()}")
    return int(stalled)


async def telegram_request(
    client: httpx.AsyncClient, method: str, **data: object
) -> Any:
    try:
        response = await client.post(method, json=data, follow_redirects=False)
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as error:
        raise TelegramError(error.response.status_code) from None
    except httpx.HTTPError:
        # Telegram URLs contain the bot token, and responses can contain notes.
        raise TelegramError from None
    except ValueError:
        raise TelegramProtocolError from None
    if (
        not isinstance(payload, dict)
        or payload.get("ok") is not True
        or "result" not in payload
    ):
        raise TelegramProtocolError
    return payload["result"]


def _file_size_allowed(size: object, max_bytes: int) -> bool:
    return size is None or (type(size) is int and 0 < size <= max_bytes)


def _retryable_file_status(status: int) -> bool:
    return status in (408, 429) or 500 <= status < 600


async def download_telegram_file(
    client: httpx.AsyncClient, file_id: str, *, max_bytes: int
) -> bytes:
    try:
        file = await telegram_request(client, "getFile", file_id=file_id)
    except TelegramProtocolError:
        raise TelegramFileRejected from None
    except TelegramError as error:
        if error.status_code is not None and not _retryable_file_status(
            error.status_code
        ):
            raise TelegramFileRejected from None
        raise
    if not isinstance(file, dict) or not _file_size_allowed(
        file.get("file_size"), max_bytes
    ):
        raise TelegramFileRejected
    path = file.get("file_path")
    if (
        not isinstance(path, str)
        or not re.fullmatch(r"[a-zA-Z0-9._/-]+", path)
        or any(part in {"", ".", ".."} for part in path.split("/"))
    ):
        raise TelegramFileRejected

    url = client.base_url.copy_with(path=f"/file{client.base_url.path}{path}")
    data = bytearray()
    try:
        async with (
            timeout(30),
            client.stream(
                "GET",
                url,
                headers={"Accept-Encoding": "identity"},
                follow_redirects=False,
            ) as response,
        ):
            if _retryable_file_status(response.status_code):
                raise TelegramError(response.status_code)
            if response.status_code != 200:
                raise TelegramFileRejected
            if (
                response.headers.get("content-encoding", "identity").strip().lower()
                != "identity"
            ):
                raise TelegramFileRejected
            content_length = response.headers.get("content-length")
            if content_length is not None:
                try:
                    declared_size = int(content_length)
                except ValueError:
                    raise TelegramFileRejected from None
                if not _file_size_allowed(declared_size, max_bytes):
                    raise TelegramFileRejected
            async for chunk in response.aiter_bytes():
                if len(data) + len(chunk) > max_bytes:
                    raise TelegramFileRejected
                data.extend(chunk)
    except (httpx.HTTPError, TimeoutError):
        raise TelegramError from None
    if not data:
        raise TelegramFileRejected
    return bytes(data)


def _photo_file_ids(sizes: object) -> list[str]:
    if not isinstance(sizes, list):
        raise TelegramFileRejected
    candidates = []
    for size in sizes:
        if not isinstance(size, dict):
            continue
        width, height = size.get("width"), size.get("height")
        candidate = size.get("file_id")
        if (
            type(width) is int
            and width > 0
            and type(height) is int
            and height > 0
            and width * height <= MAX_IMAGE_PIXELS
            and isinstance(candidate, str)
            and candidate
            and _file_size_allowed(size.get("file_size"), MAX_IMAGE_BYTES)
        ):
            candidates.append((width * height, candidate))
    return [file_id for _, file_id in sorted(candidates, reverse=True)]


async def _prepare_photo(
    client: httpx.AsyncClient, message: dict[str, Any]
) -> NoteInput:
    caption = message.get("caption", "")
    if not isinstance(caption, str):
        raise TelegramFileRejected
    for file_id in _photo_file_ids(message["photo"]):
        try:
            image = await download_telegram_file(
                client, file_id, max_bytes=MAX_IMAGE_BYTES
            )
            photo, media_type = await to_thread(decode_photo, image)
        except ValueError:
            # Telegram may omit the byte size until getFile or download.
            continue
        photo.close()
        return NoteInput.from_photo(caption, image, media_type)
    raise TelegramFileRejected


def search_reply(query: str) -> str:
    if not query or len(query) > 200 or "\0" in query:
        return "Use /search <query> with 1–200 characters."

    base = os.getenv("PKA_WEB_URL", "").strip()
    unavailable = "Web search is unavailable. Check PKA_WEB_URL."
    try:
        url = httpx.URL(base)
        host = url.host
    except (httpx.InvalidURL, UnicodeError):
        return unavailable
    if (
        url.scheme not in {"https", "http"}
        or not host
        or "%" in host
        or url.userinfo
        or "?" in base
        or "#" in base
        or "\\" in base
        or any(char.isspace() for char in base)
        or (url.port is not None and not 1 <= url.port <= 65535)
    ):
        return unavailable
    results = url.copy_merge_params({"q": query, "mode": "semantic"})
    return f"Open search results:\n{results}"


async def handle_update(
    client: httpx.AsyncClient,
    db: Postgres,
    allowed_user_ids: set[int],
    update: dict[str, Any],
) -> None:
    message = update.get("message")
    if message is None or message["chat"]["type"] != "private":
        return
    sender_id = message.get("from", {}).get("id")
    if type(sender_id) is not int or sender_id not in allowed_user_ids:
        return

    text = message.get("text")
    reply = HELP
    reply_options = {}
    note_input = None
    search = (text or "").split(maxsplit=1)
    if "photo" in message:
        if not os.getenv("LOCAL_EMBEDDINGS_URL", "").strip():
            reply = "Photo notes require local embeddings."
        else:
            try:
                note_input = await _prepare_photo(client, message)
            except ValueError:
                reply = "Could not accept that photo. Send a JPEG or PNG up to 8 MiB."
    elif "voice" in message or "audio" in message:
        if not os.getenv("WHISPER_MODEL_PATH", "").strip():
            reply = "Audio transcription is not configured."
        else:
            recording = message.get("voice", message.get("audio"))
            caption = message.get("caption", "")
            try:
                if (
                    not isinstance(recording, dict)
                    or not isinstance(recording.get("file_id"), str)
                    or not recording["file_id"]
                    or not isinstance(caption, str)
                    or not _file_size_allowed(
                        recording.get("file_size"), MAX_AUDIO_BYTES
                    )
                ):
                    raise TelegramFileRejected
                audio = await download_telegram_file(
                    client, recording["file_id"], max_bytes=MAX_AUDIO_BYTES
                )
                note_input = NoteInput.from_audio(caption, audio)
            except ValueError:
                reply = "Could not accept that recording. Send audio up to 20 MiB."
    elif search and search[0] == "/search":
        reply = search_reply(search[1].strip() if len(search) == 2 else "")
        reply_options["link_preview_options"] = {"is_disabled": True}
    elif text is not None and text != "/start":
        try:
            note_input = NoteInput.from_text(text)
        except ValueError:
            reply = "Could not accept that note. Send a shorter text note or a valid HTTP(S) link."
    if note_input is not None:
        note_id = await db.enqueue(
            str(sender_id), note_input, telegram_message_id=message["message_id"]
        )
        reply = f"Received note #{note_id}. Check its status in the web app."

    try:
        await telegram_request(
            client,
            "sendMessage",
            chat_id=message["chat"]["id"],
            text=reply,
            **reply_options,
        )
    except TelegramError:
        # A failed reply must not block later notes after handling the update.
        logger.warning("Could not send Telegram reply")


async def poll(
    client: httpx.AsyncClient, db: Postgres, allowed_user_ids: set[int]
) -> None:
    offset = 0
    while True:
        try:
            updates = await telegram_request(
                client,
                "getUpdates",
                offset=offset,
                timeout=20,
                allowed_updates=["message"],
            )
            if not isinstance(updates, list):
                raise TelegramError
            if not updates:
                # Telegram can assign a lower update ID after a week of inactivity.
                offset = 0
                HEARTBEAT.touch()
            for update in updates:
                await handle_update(client, db, allowed_user_ids, update)
                offset = update["update_id"] + 1
                HEARTBEAT.touch()
        except TelegramError as error:
            if error.status_code in (401, 404):
                raise RuntimeError(
                    "Telegram rejected the bot token. Check TELEGRAM_BOT_TOKEN."
                ) from None
            if error.status_code == 409:
                raise RuntimeError(
                    "Telegram polling conflict. Check for an active webhook or another poller."
                ) from None
            logger.warning("Could not poll Telegram; retrying")
            await sleep(2)
        except (
            asyncpg.PostgresConnectionError,
            asyncpg.AdminShutdownError,
            asyncpg.CrashShutdownError,
            asyncpg.CannotConnectNowError,
            asyncpg.TooManyConnectionsError,
            OSError,
        ) as error:
            logger.warning(
                "Could not complete Telegram capture (%s); retrying",
                type(error).__name__,
            )
            await sleep(2)
        except asyncpg.PostgresError as error:
            # PostgreSQL error details can contain the submitted note.
            raise RuntimeError(
                f"Could not save Telegram note ({type(error).__name__})."
            ) from None


async def main() -> None:
    HEARTBEAT.unlink(missing_ok=True)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN to start the bot.")
    try:
        allowed_user_ids = {
            int(value)
            for value in os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").split(",")
        }
        if min(allowed_user_ids) < 1:
            raise ValueError
    except ValueError:
        raise SystemExit(
            "Set TELEGRAM_ALLOWED_USER_IDS to comma-separated positive IDs."
        ) from None

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    async with (
        open_postgres() as db,
        httpx.AsyncClient(
            base_url=f"https://api.telegram.org/bot{token}/", timeout=30.0
        ) as client,
    ):
        await poll(client, db, allowed_user_ids)


if __name__ == "__main__":
    run(main())
