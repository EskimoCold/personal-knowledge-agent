import asyncio
import math
from functools import partial
from threading import Event

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from app.processing.exceptions import InferenceBusy, ProcessingError
from app.processing.inference import run_native
from app.processing.search import SearchRequest, SearchResult
from app.processing.search_config import (
    SEARCH_BUDGET_HEADER,
    SEARCH_NETWORK_GRACE_SECONDS,
    SEARCH_RESPONSE_GRACE_SECONDS,
    SEARCH_TIMEOUT_SECONDS,
)

MAX_REQUEST_BYTES = 64 * 1024
SEARCH_UNAVAILABLE = "Search inference is unavailable."


async def read_search_request(request: Request) -> SearchRequest:
    media_type = request.headers.get("content-type", "").partition(";")[0]
    if media_type.strip().lower() != "application/json":
        raise HTTPException(415, "Send application/json.")

    body = bytearray()
    try:
        async with asyncio.timeout(2):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                    raise HTTPException(413, "Search request is too large.")
                body.extend(chunk)
    except (TimeoutError, ClientDisconnect):
        raise HTTPException(408, "Search request was interrupted.") from None

    try:
        return SearchRequest.model_validate_json(body)
    except ValidationError:
        raise HTTPException(422, "Invalid search request.") from None


def _search_budget(request: Request) -> float:
    header = request.headers.get(SEARCH_BUDGET_HEADER)
    if header is None:
        return SEARCH_TIMEOUT_SECONDS
    try:
        requested = float(header)
    except ValueError:
        raise HTTPException(400, "Invalid search budget.") from None
    if not math.isfinite(requested) or requested <= 0:
        raise HTTPException(400, "Invalid search budget.")
    budget = min(requested, SEARCH_TIMEOUT_SECONDS) - SEARCH_NETWORK_GRACE_SECONDS
    if budget <= 0:
        raise HTTPException(503, SEARCH_UNAVAILABLE)
    return budget


def create_search_app(lifespan) -> FastAPI:
    app = FastAPI(
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
    )
    active_calls: set[asyncio.Task[SearchResult]] = set()

    def call_finished(task: asyncio.Task[SearchResult]) -> None:
        active_calls.discard(task)
        if not task.cancelled():
            task.exception()

    @app.post("/search")
    async def search(request: Request) -> SearchResult:
        loop = asyncio.get_running_loop()
        budget = _search_budget(request)
        deadline = loop.time() + budget
        stop_event = Event()
        answer_cutoff = deadline - min(SEARCH_RESPONSE_GRACE_SECONDS, budget / 10)
        ranking = None
        answer_timer = None

        def record_ranking(result: SearchResult) -> None:
            nonlocal ranking, answer_timer
            if not stop_event.is_set():
                ranking = result
                answer_timer = loop.call_at(answer_cutoff, stop_event.set)

        def publish_ranking(result: SearchResult) -> None:
            loop.call_soon_threadsafe(record_ranking, result)

        try:
            async with asyncio.timeout_at(deadline):
                payload = await read_search_request(request)
                call = partial(
                    request.state.inference.search,
                    payload,
                    stop_event,
                    publish_ranking=publish_ranking,
                )
                task = asyncio.create_task(run_native(call, stop_event))
                active_calls.add(task)
                task.add_done_callback(call_finished)
                return await asyncio.shield(task)
        except TimeoutError:
            if ranking is not None:
                return ranking
            raise HTTPException(503, SEARCH_UNAVAILABLE) from None
        except (InferenceBusy, ProcessingError):
            raise HTTPException(503, SEARCH_UNAVAILABLE) from None
        finally:
            # The native call keeps the model lock until it drains.
            stop_event.set()
            if answer_timer is not None:
                answer_timer.cancel()

    return app
