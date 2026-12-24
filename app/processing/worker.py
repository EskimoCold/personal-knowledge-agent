import asyncio
import os
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import replace

import structlog
import uvicorn

from app.logging import configure_logging
from app.notes.models import Embedding, Job, NoteInput, ProcessedNote
from app.processing import transcription
from app.processing.embeddings import Embedder, EmbeddingError, open_embedder
from app.processing.exceptions import ProcessingError
from app.processing.inference import LocalInference, NoteSummarizer, run_native
from app.processing.photo_text import enrich_photo
from app.processing.processor import extract_source, process
from app.processing.search_config import MAX_SOURCE_CHARS
from app.processing.search_service import create_search_app
from app.processing.summarizer import open_models, summary_models
from app.processing.webpage.fetcher import PageFetcher
from app.storage.postgres import Postgres, open_postgres

logger = structlog.get_logger(__name__)
PROCESSING_TIMEOUT_SECONDS = 150
EMBEDDING_TIMEOUT_SECONDS = 30
PASSAGE_TIMEOUT_SECONDS = 600
PASSAGE_OVERLAP = 100
LEASE_RENEWAL_SECONDS = 60


class _ClaimLost(Exception):
    """The note was edited, deleted or claimed by another worker."""


async def run_once(
    db: Postgres,
    embedder: Embedder | None = None,
    fetcher: PageFetcher | None = None,
    summarizer: NoteSummarizer | None = None,
) -> bool:
    job = await db.claim_job()
    if job is None:
        return False

    with structlog.contextvars.bound_contextvars(note_id=job.id, kind=job.kind):
        started = time.perf_counter()
        logger.info("job_started")
        try:
            with suppress(_ClaimLost):
                async with asyncio.TaskGroup() as group:
                    renewal = group.create_task(_renew_lease(db, job))
                    try:
                        result, error, embedding = await _process_job(
                            db, job, embedder, fetcher, summarizer
                        )
                    finally:
                        renewal.cancel()
                saved = await db.finish_job(
                    job, result, error=error, embedding=embedding
                )
                logger.info(
                    "job_finished",
                    status="failed" if error else "ready",
                    persisted=bool(saved),
                    duration_seconds=round(time.perf_counter() - started, 3),
                )
        except asyncio.CancelledError:
            logger.warning("job_cancelled")
            raise
        except Exception as exc:
            logger.error("job_aborted", error_type=type(exc).__name__)
            raise
    return True


async def _renew_lease(db: Postgres, job: Job) -> None:
    while True:
        await asyncio.sleep(LEASE_RENEWAL_SECONDS)
        if not await db.renew_job(job):
            logger.info("job_lease_lost")
            raise _ClaimLost()
        logger.info("job_lease_renewed")


async def embed_passages(
    embedder: Embedder, text: str, summary: Embedding
) -> list[tuple[int, Embedding]]:
    """Each overlapping passage fits in one search candidate."""
    passages = []
    for start in range(0, len(text), MAX_SOURCE_CHARS - PASSAGE_OVERLAP):
        source = text[start : start + MAX_SOURCE_CHARS]
        if source.strip():
            vector = await embedder.embed(source, document=True)
            if vector.model != summary.model or len(vector.values) != len(
                summary.values
            ):
                raise EmbeddingError("Incompatible passage vector.")
            passages.append((start, vector))
        if start + MAX_SOURCE_CHARS >= len(text):
            break
    return passages


async def _process_job(db, job, embedder, fetcher, summarizer):
    result = None
    embedding = None
    stage = "extraction"
    try:
        logger.info("source_extraction_started")
        note = NoteInput(job.kind, job.value)
        if job.kind == "audio":
            stage = "transcription"
            note = NoteInput(
                "audio", await transcription.transcribe_audio(job.audio or b"")
            )
        async with asyncio.timeout(PROCESSING_TIMEOUT_SECONDS):
            text, title = await extract_source(note, fetcher)
            if job.kind == "image" and job.image:
                text = await enrich_photo(job.image, text)
        logger.info("source_extracted", source_characters=len(text))
        stage = "source_checkpoint"
        if not await db.renew_job(job, text=text, page_title=title):
            raise _ClaimLost()
        stage = "generation"
        image = job.image if job.kind == "image" else None
        if job.kind == "image" and (not image or embedder is None):
            return None, "Photo embedding is unavailable.", None
        if image and not text:
            result = ProcessedNote(text="", summary=None, tags=[])
        else:
            try:
                result = await process(note, summarizer=summarizer, extracted_text=text)
            except ProcessingError:
                if not image or text == job.value:
                    raise
                # Optional generated text must not cost the photo its visual index.
                logger.warning("photo_summary_unavailable")
                result = ProcessedNote(text=text, summary=None, tags=[])
        if embedder is not None:
            stage = "embedding"
            logger.info("embedding_started")
            try:
                async with asyncio.timeout(EMBEDDING_TIMEOUT_SECONDS):
                    if image:
                        embedding = await embedder.embed(
                            result.summary or "", document=True, image=image
                        )
                    else:
                        embedding = await embedder.embed(
                            result.summary or result.text, document=True
                        )
                if (
                    job.kind in ("text", "url")
                    and result.summary
                    and result.summary != result.text
                ):
                    async with asyncio.timeout(PASSAGE_TIMEOUT_SECONDS):
                        passages = await embed_passages(
                            embedder, result.text, embedding
                        )
                    result = replace(result, passages=passages)
                logger.info("embedding_completed")
            except (EmbeddingError, TimeoutError):
                logger.warning("embedding_failed")
                if image:
                    return None, "Photo embedding is unavailable.", None
    except _ClaimLost:
        raise
    except TimeoutError:
        logger.error("job_processing_failed", stage=stage, reason="timed_out")
        return None, "Note processing timed out.", None
    except ProcessingError as exc:
        logger.warning("job_processing_failed", stage=stage, reason=str(exc))
        return None, str(exc), None
    except Exception as exc:  # noqa: BLE001 - isolate unexpected failures to this job.
        logger.error(
            "job_processing_failed", stage=stage, error_type=type(exc).__name__
        )
        return None, "Processing failed.", None
    else:
        return result, None, embedding


@asynccontextmanager
async def open_worker():
    with open_models() as get_model:
        summarizer = summary_models(get_model)
        reranker = os.getenv("SEARCH_RERANKER_MODEL_PATH", "").strip()
        answer_model = os.getenv("SEARCH_ANSWER_MODEL_PATH", "").strip()
        inference = LocalInference(
            summarizer,
            reranker=get_model(reranker) if reranker else None,
            answer_model=get_model(answer_model) if answer_model else None,
        )
        async with (
            open_embedder() as embedder,
            open_postgres() as db,
            PageFetcher.open() as fetcher,
        ):
            try:
                yield db, embedder, fetcher, inference
            finally:
                await run_native(inference.stop)


async def poll(db, embedder, fetcher, inference: LocalInference) -> None:
    logger.info("worker_started")
    while True:
        if not await run_once(db, embedder, fetcher, inference):
            await asyncio.sleep(1)


async def serve_search_and_poll(host: str) -> None:
    failure = None

    def polling_stopped(task: asyncio.Task) -> None:
        nonlocal failure
        if not task.cancelled():
            failure = task.exception()
            server.should_exit = True

    @asynccontextmanager
    async def lifespan(app):
        async with open_worker() as (db, embedder, fetcher, inference):
            polling = asyncio.create_task(poll(db, embedder, fetcher, inference))
            polling.add_done_callback(polling_stopped)
            try:
                yield {"inference": inference}
            finally:
                polling.cancel()
                await asyncio.gather(polling, return_exceptions=True)

    server = uvicorn.Server(
        uvicorn.Config(
            create_search_app(lifespan),
            host=host,
            port=8000,
            access_log=False,
            limit_concurrency=8,
            log_config=None,
        )
    )
    await server.serve()
    if failure is not None:
        raise failure


async def main() -> None:
    configure_logging()
    host = os.environ.get("SEARCH_INFERENCE_HOST", "").strip()
    if host:
        await serve_search_and_poll(host)
    else:
        async with open_worker() as resources:
            await poll(*resources)


if __name__ == "__main__":
    asyncio.run(main())
