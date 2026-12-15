import json
import re
from typing import TYPE_CHECKING

import httpx

from app.processing.webpage.exceptions import PageError, RetryablePageError
from app.processing.webpage.models import ExtractionResult

if TYPE_CHECKING:
    from app.processing.webpage.fetcher import PageFetcher

_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com"}
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")


def video_id(url: httpx.URL) -> str | None:
    if url.scheme not in {"http", "https"} or url.userinfo or url.port is not None:
        return None

    if url.host == "youtu.be":
        identifier = url.path.removeprefix("/")
    elif url.host in _YOUTUBE_HOSTS and url.path == "/watch":
        values = url.params.get_list("v")
        identifier = values[0] if len(values) == 1 else ""
    elif url.host in _YOUTUBE_HOSTS and url.path.startswith("/shorts/"):
        identifier = url.path.removeprefix("/shorts/")
    else:
        return None

    return identifier if _VIDEO_ID.fullmatch(identifier) else None


async def fetch_video(fetcher: "PageFetcher", identifier: str) -> ExtractionResult:
    async def fetch_metadata(url: str) -> ExtractionResult:
        fetcher.client.cookies.clear()
        async with fetcher.client.stream(
            "GET",
            "https://www.youtube.com/oembed",
            headers={"Accept": "application/json"},
            params={"url": url, "format": "json"},
            follow_redirects=False,
        ) as response:
            if response.status_code in {429, 502, 503, 504}:
                raise RetryablePageError(
                    f"YouTube returned HTTP {response.status_code}.",
                    response.headers.get("Retry-After"),
                )
            if response.status_code != 200:
                raise PageError(
                    f"YouTube could not provide video metadata (HTTP {response.status_code})."
                )
            body = await fetcher._read_body(response)
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise PageError("Invalid response from YouTube.") from None
        title = data.get("title") if isinstance(data, dict) else None
        if not isinstance(title, str):
            raise PageError("YouTube did not provide a valid video title.")
        title = title.strip()
        if not title or "\0" in title:
            raise PageError("YouTube did not provide a valid video title.")
        try:
            title.encode("utf-8")
        except UnicodeEncodeError:
            raise PageError("YouTube did not provide a valid video title.") from None
        return ExtractionResult(title, title, url)

    return await fetcher._with_retries(
        fetch_metadata, f"https://www.youtube.com/watch?v={identifier}"
    )
