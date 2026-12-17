import httpx
import pytest

from app.processing.webpage.config import WebpageConfig
from app.processing.webpage.exceptions import PageError
from app.processing.webpage.fetcher import PageFetcher
from app.processing.webpage.models import ExtractionResult

CANONICAL = "https://www.youtube.com/watch?v=QwErTy-_123"
OEMBED = "https://www.youtube.com/oembed"
TITLE = "An introduction to городской транспорт"


async def fetch(source, respond, **settings):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=True
    ) as client:
        return await PageFetcher(client, WebpageConfig(**settings)).fetch(source)


@pytest.mark.parametrize(
    "source",
    [
        "https://www.youtube.com/watch?v=QwErTy-_123&list=private#t=9",
        "http://youtube.com/watch?t=9&v=QwErTy-_123",
        "https://m.youtube.com/watch?v=QwErTy-_123",
        "https://youtu.be/QwErTy-_123?si=private",
        "https://www.youtube.com/shorts/QwErTy-_123?feature=share",
    ],
)
async def test_video_uses_only_canonical_link_and_returns_searchable_title(source):
    requests = []

    def respond(request):
        requests.append(request)
        assert request.method == "GET"
        assert str(request.url.copy_with(query=None)) == OEMBED
        assert dict(request.url.params) == {"url": CANONICAL, "format": "json"}
        assert request.headers["Accept"] == "application/json"
        return httpx.Response(
            200,
            json={
                "title": f"  {TITLE}  ",
                "html": "<iframe>external embed content</iframe>",
                "author_name": "Publisher",
            },
        )

    result = await fetch(source, respond)

    assert result == ExtractionResult(TITLE, TITLE, CANONICAL)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "source",
    [
        "https://www.youtube.com.example.test/watch?v=QwErTy-_123",
        "https://studio.youtube.com/watch?v=QwErTy-_123",
        "https://www.youtube.com:8443/watch?v=QwErTy-_123",
        "https://www.youtube.com/channel/QwErTy-_123",
        "https://www.youtube.com/watch?v=QwErTy-_123&v=xxxxxxxxxxx",
        "https://www.youtube.com/watch?v=QwErTy-_12%21",
        "https://youtu.be/QwErTy-_123/extra",
    ],
)
async def test_non_video_urls_use_the_existing_webpage_path(source):
    def respond(request):
        assert request.url == httpx.URL(source)
        return httpx.Response(404)

    with pytest.raises(PageError, match="Webpage server returned HTTP 404"):
        await fetch(source, respond)


async def test_video_url_with_credentials_is_rejected_before_request():
    def respond(_):
        pytest.fail("Credentials must be rejected before making a request")

    with pytest.raises(PageError, match="without credentials"):
        await fetch("https://user:password@youtu.be/QwErTy-_123", respond)


@pytest.mark.parametrize("status", (302, 401, 404))
async def test_video_failure_never_follows_redirects_or_calls_fallback(status):
    requests = []

    def respond(request):
        requests.append(request)
        assert request.url.path == "/oembed"
        return httpx.Response(
            status,
            headers={"Location": "https://external.test/private"},
            text="private",
        )

    with pytest.raises(PageError, match=rf"HTTP {status}") as caught:
        await fetch(CANONICAL + "&si=private", respond)
    assert "private" not in str(caught.value)
    assert len(requests) == 1


async def test_video_retries_transient_response_without_replaying_provider_cookie():
    responses = iter(
        (
            httpx.Response(
                429, headers={"Retry-After": "0", "Set-Cookie": "session=private"}
            ),
            httpx.Response(200, json={"title": TITLE}),
        )
    )

    def respond(request):
        assert str(request.url.copy_with(query=None)) == OEMBED
        assert "Cookie" not in request.headers
        return next(responses)

    assert (await fetch(CANONICAL, respond)).text == TITLE


@pytest.mark.parametrize(
    "body",
    (
        b"<html>private error</html>",
        b"[]",
        b'{"title":null}',
        b'{"title":"  "}',
        rb'{"title":"private\u0000"}',
        rb'{"title":"private\ud800"}',
    ),
)
async def test_video_rejects_malformed_metadata_with_safe_error(body):
    def respond(request):
        assert request.url.path == "/oembed"
        return httpx.Response(200, content=body)

    with pytest.raises(PageError, match="YouTube") as caught:
        await fetch(CANONICAL, respond)
    assert "private" not in str(caught.value)


async def test_video_metadata_uses_existing_download_limit():
    def respond(request):
        assert request.url.path == "/oembed"
        return httpx.Response(200, json={"title": TITLE})

    with pytest.raises(PageError, match="download size limit"):
        await fetch(CANONICAL, respond, max_bytes=8)
