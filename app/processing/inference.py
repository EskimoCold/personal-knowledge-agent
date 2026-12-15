import asyncio
from collections.abc import Callable
from threading import Event, Lock
from typing import Protocol

import structlog

from app.processing.exceptions import InferenceBusy, ProcessingError
from app.processing.search import (
    SearchRequest,
    SearchResult,
    answer_from_notes,
    rank_notes,
    search_notes,
)
from app.processing.summarizer import Summarizer

logger = structlog.get_logger(__name__)


class NoteSummarizer(Protocol):
    def summarize(
        self, text: str, *, article: bool = False
    ) -> tuple[str, list[str]]: ...


async def run_native[T](call: Callable[[], T], stop_event: Event | None = None) -> T:
    task = asyncio.create_task(asyncio.to_thread(call))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if stop_event is not None:
            stop_event.set()
        # Native inference must finish before the model can be reused or unloaded.
        drained = asyncio.gather(task, return_exceptions=True)
        while not drained.done():
            try:
                await asyncio.shield(drained)
            except asyncio.CancelledError:
                continue
        raise


class LocalInference:
    def __init__(
        self,
        summarizer: Summarizer,
        *,
        reranker: Summarizer | None = None,
        answer_model: Summarizer | None = None,
    ):
        self._summarizer = summarizer
        self._reranker = reranker
        self._answer_model = answer_model
        self._lock = Lock()
        self._stopped = Event()

    def summarize(self, text: str, *, article: bool = False) -> tuple[str, list[str]]:
        with self._lock:
            if self._stopped.is_set():
                raise ProcessingError("Local model is shutting down.")
            if article:
                return self._summarizer.summarize(text, article=True)
            return self._summarizer.summarize(text)

    def search(
        self,
        request: SearchRequest,
        stop_event: Event,
        *,
        publish_ranking: Callable[[SearchResult], None] | None = None,
    ) -> SearchResult:
        if self._stopped.is_set() or not self._lock.acquire(blocking=False):
            raise InferenceBusy
        try:
            if self._stopped.is_set():
                raise InferenceBusy
            if self._reranker is None and self._answer_model is None:
                return search_notes(self._summarizer, request, stop_event=stop_event)
            return self._search_in_stages(request, stop_event, publish_ranking)
        finally:
            self._lock.release()

    def _search_in_stages(
        self,
        request: SearchRequest,
        stop_event: Event,
        publish_ranking: Callable[[SearchResult], None] | None,
    ) -> SearchResult:
        candidates = rank_notes(
            self._reranker or self._summarizer, request, stop_event=stop_event
        )
        ranking = SearchResult(
            ranked_ids=[candidate.id for candidate in candidates],
            answer=None,
            citations=[],
        )
        if publish_ranking is not None:
            publish_ranking(ranking)
        try:
            answer = answer_from_notes(
                self._answer_model or self._summarizer,
                request.model_copy(update={"candidates": candidates}),
                stop_event=stop_event,
            )
        except ProcessingError as exc:
            logger.info("search_answer_unavailable", reason=str(exc))
            return ranking
        return SearchResult(
            ranked_ids=ranking.ranked_ids,
            answer=answer.answer,
            citations=answer.citations,
        )

    def stop(self) -> None:
        self._stopped.set()
        with self._lock:
            # Wait for the active call before its model context exits.
            pass
