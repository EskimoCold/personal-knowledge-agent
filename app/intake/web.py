import asyncio
import json
import os
import re
import secrets
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime, time, timedelta
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field, StrictBool, TypeAdapter, ValidationError
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from app.intake.bookmarks import MAX_BOOKMARK_BYTES, BookmarkLimitError, parse_bookmarks
from app.intake.documents import (
    MAX_DOCUMENT_BYTES,
    DocumentLimitError,
    extract_document,
)
from app.intake.exports import export_response
from app.intake.web_views import SearchExplanation, render_home, render_note
from app.notes.audio import MAX_AUDIO_BYTES
from app.notes.images import MAX_IMAGE_BYTES, decode_photo
from app.notes.models import Note, NoteInput
from app.processing.embeddings import EmbeddingError, open_embedder
from app.processing.exceptions import SearchUnavailable
from app.processing.search import SearchCandidate, SearchRequest
from app.processing.search_client import SearchClient, open_search_client
from app.processing.search_config import (
    MAX_SEARCH_CANDIDATES,
    MAX_SOURCE_CHARS,
    SEARCH_TIMEOUT_SECONDS,
)
from app.storage.postgres import URLConflict, open_postgres


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with (
        open_postgres() as db,
        open_embedder() as embedder,
        open_search_client() as search_client,
    ):
        pending = set()
        try:
            yield {
                "db": db,
                "embedder": embedder,
                "search_client": search_client,
                "pending_searches": pending,
            }
        finally:
            await asyncio.gather(*pending, return_exceptions=True)


async def search_stage(coroutine, pending: set[asyncio.Task]):
    task = asyncio.create_task(coroutine)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # A pool connection may need time to reset. Drain it before shutdown
        # without holding up the timed-out HTTP response.
        task.cancel()
        pending.add(task)

        def finished(done):
            pending.discard(done)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finished)
        raise


app = FastAPI(
    title="Personal Knowledge Agent",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)
basic = HTTPBasic()


async def require_owner(
    credentials: Annotated[HTTPBasicCredentials, Depends(basic)],
) -> str:
    try:
        users = json.loads(os.environ.get("PKA_WEB_USERS", "{}"))
    except ValueError:
        users = {}

    owner_id = credentials.username
    password = users.get(owner_id) if isinstance(users, dict) else None
    if (
        re.fullmatch(r"[1-9][0-9]*", owner_id)
        and isinstance(password, str)
        and password
        and password.isascii()
        and secrets.compare_digest(password.encode(), credentials.password.encode())
    ):
        return owner_id

    raise HTTPException(
        401, "Invalid credentials", headers={"WWW-Authenticate": "Basic"}
    )


Owner = Annotated[str, Depends(require_owner)]
NoteId = Annotated[int, Path(gt=0, le=2**63 - 1)]
search_limit = TypeAdapter(Annotated[int, Field(ge=1, le=50)])
PAGE_SIZE = 50


def search_evidence(note: Note) -> str:
    if note.match_start is not None and note.text:
        return note.text[note.match_start : note.match_start + MAX_SOURCE_CHARS].strip()
    source = (note.text or "").strip()
    summary = (note.summary or "").strip()
    if note.kind != "url":
        source = source or note.value.strip()
    else:
        url = note.value.strip()
        if source == url:
            source = ""
        if summary == url:
            summary = ""

    if not source or not summary or source == summary:
        return (source or summary)[:MAX_SOURCE_CHARS]

    if note.kind == "url":
        first = summary[: MAX_SOURCE_CHARS // 3].rstrip()
        remainder = source
    else:
        first = source[: MAX_SOURCE_CHARS * 2 // 3].rstrip()
        remainder = summary
    return f"{first}\n\n{remainder[: MAX_SOURCE_CHARS - len(first) - 2]}"


async def enhance_semantic_results(
    client: SearchClient, query: str, notes: list[Note], deadline: float
) -> tuple[list[Note], SearchExplanation]:
    candidates = []
    sources = {}
    for note in notes[:MAX_SEARCH_CANDIDATES]:
        evidence = search_evidence(note)
        if evidence:
            candidates.append(SearchCandidate(id=note.id, text=evidence))
            sources[note.id] = note

    if not candidates:
        return notes, SearchExplanation("Matching notes have no text to answer from.")

    try:
        result = await client.search(
            SearchRequest(query=query, candidates=candidates),
            budget=deadline - asyncio.get_running_loop().time(),
        )
    except SearchUnavailable:
        return notes, SearchExplanation(
            "LLM search is unavailable. Showing vector matches."
        )

    ranked_ids = set(result.ranked_ids)
    rank_order = iter(result.ranked_ids)
    ordered = [
        sources[next(rank_order)] if note.id in ranked_ids else note for note in notes
    ]
    return ordered, SearchExplanation(
        result.answer
        or "The matching notes did not provide enough evidence to answer.",
        sources=tuple(sources[note_id] for note_id in result.citations),
        reranked=bool(ranked_ids),
    )


def notebook_zone(tz: str | None) -> ZoneInfo:
    try:
        return ZoneInfo("UTC" if tz is None else tz)
    except (ValueError, ZoneInfoNotFoundError, UnicodeError):
        raise HTTPException(422, "Choose a valid timezone.") from None


def date_bounds(start: str, through: str, zone: ZoneInfo) -> dict[str, datetime]:
    def midnight(raw: str, *, next_day: bool = False) -> datetime:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", raw):
            raise ValueError
        day = date.fromisoformat(raw) + timedelta(days=int(next_day))
        return datetime.combine(day, time.min, zone).astimezone(UTC)

    try:
        bounds = {}
        if start:
            bounds["saved_from"] = midnight(start)
        if through:
            bounds["saved_before"] = midnight(through, next_day=True)
    except (ValueError, OverflowError):
        raise HTTPException(422, "Choose a valid calendar date.") from None
    if start and through and start > through:
        raise HTTPException(422, "From must be on or before Through.")
    return bounds


@app.get("/", response_class=HTMLResponse)
async def home(
    request: Request,
    owner_id: Owner,
    q: Annotated[str, Query(max_length=200)] = "",
    mode: Literal["keyword", "semantic"] | None = None,
    k: str = "20",
    tag: Annotated[str, Query(max_length=200)] = "",
    page: Annotated[int, Query(ge=1, le=(2**63 - 1) // PAGE_SIZE)] = 1,
    start: Annotated[str, Query(alias="from")] = "",
    through: str = "",
    tz: Annotated[str | None, Query(max_length=128)] = None,
) -> HTMLResponse:
    if "\0" in q or "\0" in tag:
        raise HTTPException(422, "Search terms cannot contain NUL bytes.")

    tag = tag.strip()
    try:
        result_limit = search_limit.validate_python(k)
    except ValidationError:
        if mode == "semantic":
            raise HTTPException(422, "Choose a result count from 1 to 50.") from None
        result_limit = 20

    zone = None
    date_error = None
    try:
        zone = notebook_zone(tz)
        filters = dict(date_bounds(start, through, zone))
        if tag:
            filters["tag"] = tag
    except HTTPException as exc:
        date_error = exc.detail
    query = q.strip()
    db = request.state.db
    embedder = request.state.embedder
    search_client = request.state.search_client
    search_error = None
    explanation = None
    notes = []
    has_next = False
    if not date_error and query and mode == "semantic":
        if embedder is None:
            search_error = "Semantic search is not configured."
        else:
            deadline = asyncio.get_running_loop().time() + SEARCH_TIMEOUT_SECONDS
            try:
                async with asyncio.timeout_at(deadline):
                    pending = request.state.pending_searches
                    embedding = await search_stage(embedder.embed(query), pending)
                    pool_limit = (
                        max(result_limit, MAX_SEARCH_CANDIDATES)
                        if search_client is not None
                        else result_limit
                    )
                    notes = await search_stage(
                        db.search_similar(
                            owner_id, embedding, limit=pool_limit, **filters
                        ),
                        pending,
                    )
                    if search_client is not None and notes:
                        notes, explanation = await search_stage(
                            enhance_semantic_results(
                                search_client, query, notes, deadline
                            ),
                            pending,
                        )
            except (EmbeddingError, TimeoutError):
                if notes:
                    explanation = SearchExplanation(
                        "Search timed out. Showing vector matches."
                    )
                else:
                    search_error = "Semantic search is unavailable."
            notes = notes[:result_limit]
    elif not date_error:
        notes = await db.list_notes(
            owner_id,
            query,
            limit=PAGE_SIZE + 1,
            offset=(page - 1) * PAGE_SIZE,
            **filters,
        )
        has_next = len(notes) > PAGE_SIZE
        notes = notes[:PAGE_SIZE]

    return render_home(
        notes,
        q,
        root_path=request.scope.get("root_path", ""),
        result_limit=result_limit,
        tag=tag,
        page_number=page,
        has_next=has_next,
        start=start,
        through=through,
        zone=zone if tz is not None or start or through else None,
        date_error=date_error,
        semantic_available=embedder is not None,
        semantic_selected=mode == "semantic"
        or (mode is None and not query and embedder is not None),
        photos_available=getattr(embedder, "supports_images", False),
        audio_available=bool(os.getenv("WHISPER_MODEL_PATH", "").strip()),
        search_error=search_error,
        explanation=explanation,
        answers_available=search_client is not None and embedder is not None,
    )


@app.get("/notes/{note_id}", response_class=HTMLResponse)
async def detail(
    request: Request,
    note_id: NoteId,
    owner_id: Owner,
    tz: Annotated[str | None, Query(max_length=128)] = None,
) -> HTMLResponse:
    note = await request.state.db.get_note(owner_id, note_id)
    if note is None:
        raise HTTPException(404, "Note not found")
    return render_note(
        note,
        root_path=request.scope.get("root_path", ""),
        zone=notebook_zone(tz) if tz is not None else None,
    )


@app.get("/notes/{note_id}/photo")
async def photo(
    request: Request,
    note_id: NoteId,
    owner_id: Owner,
) -> Response:
    saved = await request.state.db.get_photo(owner_id, note_id)
    if saved is None:
        raise HTTPException(404, "Photo not found")
    image, media_type = saved
    return Response(
        image,
        media_type=media_type,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; sandbox",
            "Cross-Origin-Resource-Policy": "same-origin",
            "X-Content-Type-Options": "nosniff",
        },
    )


async def require_json(request: Request) -> None:
    content_type = (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
    )
    if content_type != "application/json":
        raise HTTPException(415, "Send application/json")


class NoteSubmission(BaseModel):
    value: str


class TagChange(BaseModel):
    tag: str
    action: Literal["add", "remove"]


class DeleteConfirmation(BaseModel):
    confirmed: StrictBool


def mutation_response(found: bool) -> Response:
    if not found:
        raise HTTPException(404, "Note not found")
    return Response(status_code=204)


@app.patch("/api/notes/{note_id}", dependencies=[Depends(require_json)])
async def edit_note(
    request: Request, note_id: NoteId, payload: NoteSubmission, owner_id: Owner
) -> Response:
    try:
        found = await request.state.db.edit_note(owner_id, note_id, payload.value)
    except URLConflict as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return mutation_response(found)


@app.post("/api/notes/{note_id}/tags", dependencies=[Depends(require_json)])
async def change_tag(
    request: Request, note_id: NoteId, payload: TagChange, owner_id: Owner
) -> Response:
    try:
        found = await request.state.db.change_tag(
            owner_id, note_id, payload.tag, payload.action
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return mutation_response(found)


@app.delete("/api/notes/{note_id}", dependencies=[Depends(require_json)])
async def delete_note(
    request: Request, note_id: NoteId, payload: DeleteConfirmation, owner_id: Owner
) -> Response:
    if not payload.confirmed:
        raise HTTPException(422, "Confirm permanent deletion.")
    return mutation_response(await request.state.db.delete_note(owner_id, note_id))


@app.post("/api/notes", status_code=201, dependencies=[Depends(require_json)])
async def create_note(
    request: Request, payload: NoteSubmission, owner_id: Owner
) -> dict[str, int]:
    try:
        note_input = NoteInput.from_text(payload.value)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {"id": await request.state.db.enqueue(owner_id, note_input)}


class UploadTooLarge(MultiPartException):
    """The upload exceeded its total request size limit."""


class UploadFormParser(MultiPartParser):
    complete = False

    def on_end(self) -> None:
        self.complete = True


async def upload_stream(request: Request, limit: int) -> AsyncGenerator[bytes, None]:
    size = 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit + 64 * 1024:
                raise UploadTooLarge("File exceeds the upload limit.")
            yield chunk
    except ClientDisconnect:
        raise MultiPartException("Upload was interrupted.") from None


@app.post("/api/photos", status_code=201)
async def create_photo(request: Request, owner_id: Owner) -> dict[str, int]:
    if request.headers.get("x-pka-upload") != "1":
        raise HTTPException(403, "Missing photo upload header.")
    if not getattr(request.state.embedder, "supports_images", False):
        raise HTTPException(503, "Photo uploads require local embeddings.")
    image, caption = await read_upload(request, "photo", MAX_IMAGE_BYTES)
    try:
        _, media_type = await run_in_threadpool(decode_photo, image)
        note_input = NoteInput.from_photo(caption, image, media_type)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return {"id": await request.state.db.enqueue(owner_id, note_input)}


@app.post("/api/audio", status_code=201)
async def create_audio(request: Request, owner_id: Owner) -> dict[str, int]:
    if request.headers.get("x-pka-upload") != "1":
        raise HTTPException(403, "Missing audio upload header.")
    if not os.getenv("WHISPER_MODEL_PATH", "").strip():
        raise HTTPException(503, "Audio transcription is not configured.")
    audio, caption = await read_upload(request, "audio", MAX_AUDIO_BYTES)
    try:
        note_input = NoteInput.from_audio(caption, audio)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return {"id": await request.state.db.enqueue(owner_id, note_input)}


async def read_upload(request: Request, field: str, limit: int) -> tuple[bytes, str]:
    invalid = f"Upload one {field} file and an optional caption."
    content_type = request.headers.get("content-type", "").partition(";")[0]
    if content_type.strip().lower() != "multipart/form-data":
        raise HTTPException(415, "Send multipart/form-data.")
    parser = UploadFormParser(
        request.headers,
        upload_stream(request, limit),
        max_files=1,
        max_fields=1,
        max_part_size=48_000,
    )
    try:
        form = await parser.parse()
    except UploadTooLarge as exc:
        raise HTTPException(413, exc.message) from None
    except (MultiPartException, MultipartParseError):
        raise HTTPException(422, invalid) from None
    try:
        upload = form.get(field)
        caption = form.get("caption", "")
        if (
            not parser.complete
            or not isinstance(upload, UploadFile)
            or not isinstance(caption, str)
            or set(form) - {field, "caption"}
        ):
            raise HTTPException(422, invalid)
        data = await upload.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, "File exceeds the upload limit.")
        return data, caption
    finally:
        await form.close()


@app.post("/api/bookmarks")
async def import_bookmarks(request: Request, owner_id: Owner) -> dict[str, int]:
    if request.headers.get("x-pka-upload") != "1":
        raise HTTPException(403, "Missing bookmark upload header.")
    if (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/octet-stream"
    ):
        raise HTTPException(415, "Send a browser bookmark file.")
    data = bytearray()
    try:
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_BOOKMARK_BYTES:
                raise BookmarkLimitError("Import a bookmark file up to 8 MiB.")
            data.extend(chunk)
        entries, skipped = await run_in_threadpool(parse_bookmarks, data)
    except ClientDisconnect:
        raise HTTPException(422, "Bookmark upload was interrupted.") from None
    except BookmarkLimitError as exc:
        raise HTTPException(413, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    added, existing = await request.state.db.import_bookmarks(owner_id, entries)
    return {"added": added, "already_saved": existing, "skipped": skipped}


@app.post("/api/documents", status_code=201)
async def import_document(
    request: Request,
    owner_id: Owner,
    filename: Annotated[str, Query(min_length=1, max_length=255)],
) -> dict[str, int]:
    if request.headers.get("x-pka-upload") != "1":
        raise HTTPException(403, "Missing document upload header.")
    if (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/octet-stream"
    ):
        raise HTTPException(415, "Send a document file.")
    if "/" in filename or "\\" in filename or not filename.isprintable():
        raise HTTPException(422, "Choose a valid document filename.")
    data = bytearray()
    try:
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_DOCUMENT_BYTES:
                raise DocumentLimitError("Upload a document up to 8 MiB.")
            data.extend(chunk)
        text = await run_in_threadpool(extract_document, filename, bytes(data))
        note = NoteInput.from_document(filename, text)
    except ClientDisconnect:
        raise HTTPException(422, "Document upload was interrupted.") from None
    except DocumentLimitError as error:
        raise HTTPException(413, str(error)) from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return {"id": await request.state.db.enqueue(owner_id, note)}


async def export_rows(request: Request, owner_id: Owner):
    async with request.state.db.export_notes(owner_id) as rows:
        yield rows


@app.get("/api/export/{format}")
async def export_collection(format: Literal["json", "md"], rows=Depends(export_rows)):
    return export_response(rows, format)
