import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal
from uuid import uuid4

import asyncpg

from app.notes.models import (
    Embedding,
    Job,
    Note,
    NoteInput,
    ProcessedNote,
    custom_tag,
    validated_edit_value,
)


class URLConflict(ValueError):
    """The owner already has a note for the requested URL."""


@asynccontextmanager
async def open_postgres(dsn: str | None = None) -> AsyncIterator["Postgres"]:
    async with asyncpg.create_pool(
        dsn if dsn is not None else os.environ["DATABASE_URL"],
        min_size=1,
        max_size=4,
        timeout=5,
        command_timeout=15,
    ) as pool:
        yield Postgres(pool)


class Postgres:
    def __init__(self, pool: asyncpg.Pool):
        self._pool = pool

    @asynccontextmanager
    async def _url_transaction(
        self, owner_id: str
    ) -> AsyncIterator[asyncpg.Connection]:
        async with self._pool.acquire() as conn, conn.transaction():
            # A whole bookmark import and individual saves share this owner lock.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", owner_id
            )
            yield conn

    async def _url_id(
        self, conn: asyncpg.Connection, owner_id: str, url: str
    ) -> int | None:
        return await conn.fetchval(
            """SELECT id FROM notes WHERE owner_id=$1 AND kind='url'
               AND md5(value)=md5($2) AND value=$2 ORDER BY id LIMIT 1""",
            owner_id,
            url,
        )

    async def _save_url(
        self,
        conn: asyncpg.Connection,
        owner_id: str,
        url: str,
        *,
        title: str | None = None,
        telegram_message_id: int | None = None,
    ) -> tuple[int, bool]:
        if telegram_message_id is not None:
            replay = await conn.fetchval(
                "SELECT id FROM notes WHERE owner_id=$1 AND telegram_message_id=$2",
                owner_id,
                telegram_message_id,
            )
            if replay is not None:
                return replay, False
        existing = await self._url_id(conn, owner_id, url)
        if existing is not None:
            if title is not None:
                # Re-import can restore a lost name without replacing a saved one.
                await conn.execute(
                    """UPDATE notes SET bookmark_title=$3
                       WHERE owner_id=$1 AND id=$2 AND bookmark_title IS NULL""",
                    owner_id,
                    existing,
                    title,
                )
            return existing, False
        note_id = await conn.fetchval(
            """INSERT INTO notes(owner_id, kind, value, bookmark_title, telegram_message_id)
               VALUES ($1,'url',$2,$3,$4)
               ON CONFLICT (owner_id, telegram_message_id)
               DO UPDATE SET telegram_message_id=EXCLUDED.telegram_message_id RETURNING id""",
            owner_id,
            url,
            title,
            telegram_message_id,
        )
        return note_id, True

    async def enqueue(
        self,
        owner_id: str,
        note_input: NoteInput,
        *,
        telegram_message_id: int | None = None,
    ) -> int:
        if note_input.kind == "url":
            async with self._url_transaction(owner_id) as conn:
                note_id, _ = await self._save_url(
                    conn,
                    owner_id,
                    note_input.value,
                    telegram_message_id=telegram_message_id,
                )
                return note_id
        return await self._pool.fetchval(
            """
            INSERT INTO notes (
                owner_id, kind, value, telegram_message_id, image_data, image_media_type,
                document_name, audio_data
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT (owner_id, telegram_message_id)
            DO UPDATE SET telegram_message_id = EXCLUDED.telegram_message_id
            RETURNING id
            """,
            owner_id,
            note_input.kind,
            note_input.value,
            telegram_message_id,
            note_input.image,
            note_input.image_media_type,
            note_input.document_name,
            note_input.audio,
        )

    async def import_bookmarks(
        self, owner_id: str, entries: list[tuple[NoteInput, str | None]]
    ) -> tuple[int, int]:
        added = 0
        async with self._url_transaction(owner_id) as conn:
            for note, title in entries:
                _, inserted = await self._save_url(
                    conn, owner_id, note.value, title=title
                )
                added += inserted
        return added, len(entries) - added

    async def list_notes(
        self,
        owner_id: str,
        query: str = "",
        *,
        saved_from: datetime | None = None,
        saved_before: datetime | None = None,
        tag: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> list[Note]:
        sql = """
            SELECT id, kind, value, status, text, summary, tags, custom_tags, error,
                   page_title, bookmark_title, saved_at, document_name
            FROM notes
            WHERE owner_id = $1
              AND ($2::timestamptz IS NULL OR saved_at >= $2)
              AND ($3::timestamptz IS NULL OR saved_at < $3)
              AND ($4 = '' OR search_tags @> ARRAY[lower($4)])
        """
        args = [owner_id, saved_from, saved_before, tag, limit, offset]
        query = query.strip()
        if query:
            literal = query.replace("!", "!!").replace("%", "!%").replace("_", "!_")
            args.extend((query, f"%{literal}%"))
            sql += """
              AND (search_vector @@ plainto_tsquery('simple', $7)
                   OR search_text LIKE lower($8) ESCAPE '!')
              ORDER BY ts_rank_cd(search_vector, plainto_tsquery('simple', $7)) DESC,
                       (search_text LIKE lower($8) ESCAPE '!') DESC, id DESC
            """
        else:
            sql += " ORDER BY id DESC"
        rows = await self._pool.fetch(sql + " LIMIT $5 OFFSET $6", *args)
        return [Note(**row) for row in rows]

    async def get_note(self, owner_id: str, note_id: int) -> Note | None:
        row = await self._pool.fetchrow(
            """
            SELECT id, kind, value, status, text, summary, tags, custom_tags, error,
                   page_title, bookmark_title, saved_at, document_name
            FROM notes
            WHERE owner_id = $1 AND id = $2
            """,
            owner_id,
            note_id,
        )
        return Note(**row) if row is not None else None

    async def edit_note(self, owner_id: str, note_id: int, value: str) -> bool:
        # Take the same lock as URL saves before locking the note.
        async with self._url_transaction(owner_id) as conn:
            row = await conn.fetchrow(
                "SELECT kind, value, document_name FROM notes WHERE owner_id=$1 AND id=$2 FOR UPDATE",
                owner_id,
                note_id,
            )
            if row is None:
                return False
            if row["value"] == value:
                return True
            value = validated_edit_value(row["kind"], value, row["document_name"])
            if row["value"] == value:
                return True
            if (
                row["kind"] == "url"
                and await self._url_id(conn, owner_id, value) is not None
            ):
                raise URLConflict("You already have a note for this URL.")
            await conn.execute(
                """UPDATE notes SET value=$3, status='queued', claim_token=NULL, lease_until=NULL,
                       text=NULL, page_title=NULL, bookmark_title=NULL, summary=NULL, tags='{}', error=NULL,
                       embedding=NULL, embedding_model=NULL
                   WHERE owner_id=$1 AND id=$2""",
                owner_id,
                note_id,
                value,
            )
            await conn.execute("DELETE FROM note_passages WHERE note_id=$1", note_id)
            return True

    async def change_tag(
        self, owner_id: str, note_id: int, tag: str, action: Literal["add", "remove"]
    ) -> bool:
        updated = await self._pool.fetchval(
            """UPDATE notes SET custom_tags = CASE
                   WHEN $4 = 'remove' THEN array_remove(custom_tags, $3)
                   WHEN $3 = ANY(custom_tags) THEN custom_tags
                   ELSE array_append(custom_tags, $3) END
               WHERE owner_id=$1 AND id=$2 RETURNING id""",
            owner_id,
            note_id,
            custom_tag(tag),
            action,
        )
        return updated is not None

    async def delete_note(self, owner_id: str, note_id: int) -> bool:
        deleted = await self._pool.fetchval(
            "DELETE FROM notes WHERE owner_id=$1 AND id=$2 RETURNING id",
            owner_id,
            note_id,
        )
        return deleted is not None

    async def get_photo(self, owner_id: str, note_id: int) -> tuple[bytes, str] | None:
        row = await self._pool.fetchrow(
            """
            SELECT image_data, image_media_type
            FROM notes
            WHERE owner_id = $1 AND id = $2 AND kind = 'image'
            """,
            owner_id,
            note_id,
        )
        return (row["image_data"], row["image_media_type"]) if row is not None else None

    async def claim_job(self) -> Job | None:
        # Active workers renew this lease while local CPU/GPU inference runs.
        row = await self._pool.fetchrow(
            """
            WITH next_note AS (
                SELECT id FROM notes
                WHERE status = 'queued' OR (status = 'processing' AND lease_until <= now())
                ORDER BY id
                LIMIT 1
                FOR UPDATE SKIP LOCKED
            )
            UPDATE notes
            SET status = 'processing', claim_token = $1, lease_until = now() + interval '4 minutes'
            FROM next_note
            WHERE notes.id = next_note.id
            RETURNING notes.id, notes.kind, notes.value, notes.claim_token,
                      notes.image_data AS image, notes.audio_data AS audio
            """,
            uuid4(),
        )
        return Job(**row) if row is not None else None

    async def renew_job(
        self, job: Job, *, text: str | None = None, page_title: str | None = None
    ) -> bool:
        note_id = await self._pool.fetchval(
            """
            UPDATE notes
            SET lease_until = now() + interval '4 minutes', text = COALESCE($3, text),
                page_title = COALESCE($4, page_title)
            WHERE id = $1 AND claim_token = $2 AND status = 'processing'
              AND lease_until > now()
            RETURNING id
            """,
            job.id,
            job.claim_token,
            text,
            page_title,
        )
        return note_id is not None

    async def finish_job(
        self,
        job: Job,
        result: ProcessedNote | None,
        *,
        error: str | None = None,
        embedding: Embedding | None = None,
    ) -> bool:
        if result is None:
            status, text, summary, tags = "failed", None, None, []
            embedding = None
        else:
            status, text, summary, tags = (
                "ready",
                result.text,
                result.summary,
                result.tags,
            )

        async with self._pool.acquire() as conn, conn.transaction():
            note_id = await conn.fetchval(
                """
                UPDATE notes
                SET status = $1, text = COALESCE($2, text), summary = $3, tags = $4, error = $5,
                    embedding = $6::double precision[]::vector, embedding_model = $7,
                    claim_token = NULL, lease_until = NULL
                WHERE id = $8 AND claim_token = $9
                RETURNING id
                """,
                status,
                text,
                summary,
                tags,
                error,
                embedding.values if embedding is not None else None,
                embedding.model if embedding is not None else None,
                job.id,
                job.claim_token,
            )
            if note_id is None:
                return False
            await conn.execute("DELETE FROM note_passages WHERE note_id=$1", note_id)
            if result and result.passages:
                await conn.executemany(
                    """INSERT INTO note_passages (note_id, start_pos, embedding)
                       VALUES ($1, $2, $3::double precision[]::vector)""",
                    [
                        (note_id, start, vector.values)
                        for start, vector in result.passages
                    ],
                )
            return True

    async def search_similar(
        self,
        owner_id: str,
        embedding: Embedding,
        *,
        limit: int = 20,
        saved_from: datetime | None = None,
        saved_before: datetime | None = None,
        tag: str = "",
    ) -> list[Note]:
        rows = await self._pool.fetch(
            """
            SELECT id, kind, value, status, text, summary, tags, custom_tags, error,
                   page_title, bookmark_title, saved_at, document_name,
                   best.start_pos AS match_start, best.cosine_distance
            FROM notes n
            CROSS JOIN LATERAL (
                SELECT NULL::integer AS start_pos,
                       n.embedding <=> $4::double precision[]::vector AS cosine_distance
                UNION ALL
                SELECT p.start_pos, p.embedding <=> $4::double precision[]::vector
                FROM note_passages p
                WHERE p.note_id = n.id AND public.vector_dims(p.embedding) = $3
                ORDER BY cosine_distance, start_pos
                LIMIT 1
            ) best
            WHERE owner_id = $1 AND status = 'ready'
              AND embedding_model = $2 AND public.vector_dims(embedding) = $3
              AND ($6::timestamptz IS NULL OR saved_at >= $6)
              AND ($7::timestamptz IS NULL OR saved_at < $7)
              AND ($8 = '' OR search_tags @> ARRAY[lower($8)])
            ORDER BY cosine_distance, id DESC
            LIMIT $5
            """,
            owner_id,
            embedding.model,
            len(embedding.values),
            embedding.values,
            limit,
            saved_from,
            saved_before,
            tag,
        )
        return [Note(**row) for row in rows]

    @asynccontextmanager
    async def export_notes(
        self, owner_id: str
    ) -> AsyncIterator[AsyncIterator[asyncpg.Record]]:
        async with (
            self._pool.acquire() as conn,
            conn.transaction(isolation="repeatable_read", readonly=True),
        ):
            # Stream a single photo or recording at a time.
            rows = conn.cursor(
                """
                SELECT id, kind, value, status, text, summary, tags, custom_tags, error,
                       page_title, bookmark_title, document_name, saved_at, image_media_type, image_data, audio_data
                FROM notes WHERE owner_id = $1 ORDER BY id
                """,
                owner_id,
                prefetch=1,
            )
            yield aiter(rows)
