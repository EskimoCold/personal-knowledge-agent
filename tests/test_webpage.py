import asyncio
import gzip
import os
import socket
import ssl
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpcore
import httpx
import pytest

from app.processing.webpage.config import WebpageConfig
from app.processing.webpage.exceptions import PageError
from app.processing.webpage.fetcher import PageFetcher

ARTICLE = Path(__file__).with_name("fixtures").joinpath("article.html").read_bytes()


class Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks, delay=0):
        self.chunks = chunks
        self.delay = delay
        self.closed = False
        self.reads = 0

    async def __aiter__(self):
        for chunk in self.chunks:
            if self.delay:
                await asyncio.sleep(self.delay)
            self.reads += 1
            yield chunk

    async def aclose(self):
        self.closed = True


def html_response(body=ARTICLE, **kwargs):
    return httpx.Response(
        200,
        headers={"Content-Type": "text/html; charset=utf-8", **kwargs},
        stream=Chunks(body),
    )


def address_records(*addresses):
    return [
        (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 443, 0, 0))
        if ":" in ip
        else (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 443))
        for ip in addresses
    ]


def article_stream():
    response = (
        b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: "
        + str(len(ARTICLE)).encode()
        + b"\r\n\r\n"
        + ARTICLE
    )
    return httpcore.AsyncMockStream([response])


@pytest.fixture
async def network(monkeypatch):
    resolve = AsyncMock(return_value=address_records("93.184.215.14"))
    connect = AsyncMock(return_value=httpcore.AsyncMockStream([]))
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect)
    return resolve, connect


@pytest.mark.parametrize(
    "addresses",
    [
        ("127.0.0.1",),
        ("10.0.0.4",),
        ("169.254.1.1",),
        ("::1",),
        ("fc00::1",),
        ("::ffff:10.0.0.4",),
        ("ff02::1",),
        ("93.184.215.14", "fc00::1"),
        (),
    ],
)
async def test_open_refuses_non_public_or_missing_dns_destinations(network, addresses):
    resolve, connect = network
    resolve.return_value = address_records(*addresses)
    async with PageFetcher.open() as fetcher:
        with pytest.raises(PageError, match="public|resolve"):
            await fetcher.fetch("https://article.test/")
    connect.assert_not_awaited()


@pytest.mark.parametrize("address", ["93.184.215.14", "2606:4700::1111"])
async def test_open_connects_to_validated_ip_with_original_https_hostname(
    network, address
):
    resolve, connect = network
    resolve.return_value = address_records(address)
    stream = article_stream()
    stream.start_tls = AsyncMock(return_value=stream)
    stream.write = AsyncMock()
    connect.return_value = stream

    with patch(
        "ssl.create_default_context", wraps=ssl.create_default_context
    ) as tls_context:
        async with PageFetcher.open() as fetcher:
            page = await fetcher.fetch("https://article.test/")

    assert "fresh vegetables" in page.text
    assert connect.await_args.args[:2] == (address, 443)
    assert stream.start_tls.await_args.kwargs["server_hostname"] == "article.test"
    tls = stream.start_tls.await_args.kwargs["ssl_context"]
    assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
    assert tls_context.call_args.kwargs.get("cafile")
    assert b"Host: article.test\r\n" in stream.write.await_args_list[0].args[0]


async def test_open_tries_next_validated_address_after_connect_timeout(network):
    resolve, connect = network
    ipv6, ipv4 = "2606:4700::1111", "93.184.215.14"
    resolve.return_value = address_records(ipv6, ipv4)
    connect.side_effect = [httpcore.ConnectTimeout(), article_stream()]

    async with PageFetcher.open() as fetcher:
        page = await fetcher.fetch("https://article.test/")

    assert "fresh vegetables" in page.text
    first, second = connect.await_args_list
    assert (first.args[0], second.args[0]) == (ipv6, ipv4)
    assert 0 < first.kwargs["timeout"] < fetcher.settings.timeout_seconds
    resolve.assert_awaited_once()


@pytest.mark.parametrize(
    "response",
    [
        b"HTTP/1.1 302 Found\r\nLocation: https://redirect.test/\r\n",
        b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\n",
    ],
)
async def test_open_rechecks_dns_for_redirect_and_reconnect(network, response):
    resolve, connect = network
    resolve.side_effect = [address_records("93.184.215.14"), address_records("::1")]
    connect.return_value = httpcore.AsyncMockStream(
        [response + b"Content-Length: 0\r\nConnection: close\r\n\r\n"]
    )
    async with PageFetcher.open() as fetcher:
        with pytest.raises(PageError, match="public"):
            await fetcher.fetch("https://article.test/")
    assert resolve.await_count == 2
    connect.assert_awaited_once()


class TestFetch:
    @pytest.mark.parametrize(
        "response",
        [
            html_response(b"<html><script>load()</script></html>"),
            httpx.Response(200, headers={"Content-Type": "application/pdf"}),
            httpx.Response(200),
        ],
    )
    async def test_disabled_fallback_never_forwards_url(self, monkeypatch, response):
        monkeypatch.setenv("KEENABLE_ENABLED", "false")
        requests = []

        def respond(request):
            requests.append(request.url.host)
            if len(requests) == 1:
                return httpx.Response(
                    302, headers={"Location": "https://target.test/x"}
                )
            return response

        monkeypatch.setattr(
            "app.processing.webpage.fetcher.PublicPageTransport",
            lambda: httpx.MockTransport(respond),
        )
        async with PageFetcher.open() as fetcher:
            with pytest.raises(PageError):
                await fetcher.fetch("https://article.test/?private=1#/secret")
        assert requests == ["article.test", "target.test"]

    async def fetch(self, handler, url="https://article.test/start", **settings):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), trust_env=False
        ) as client:
            return await PageFetcher(client, WebpageConfig(**settings)).fetch(url)

    async def test_extracts_article_and_title_without_navigation_or_comments(self):
        page = await self.fetch(lambda _: html_response())
        assert "A city garden can provide fresh vegetables" in page.text
        assert "Navigation marker" not in page.text
        assert "Footer marker" not in page.text
        assert "Comment marker" not in page.text
        assert page.title == "Growing a city garden"
        assert page.final_url == "https://article.test/start"

    async def test_title_is_optional_and_xhtml_is_supported(self):
        body = ARTICLE.replace(b"<title>Growing a city garden</title>", b"").replace(
            b"<h1>Growing a city garden</h1>", b""
        )
        page = await self.fetch(
            lambda _: html_response(body, **{"Content-Type": "application/xhtml+xml"})
        )
        assert page.text
        assert page.title is None

    async def test_honors_response_charset_and_html_declared_encoding(self):
        body = ARTICLE.replace(b"A city garden", "Un jardin d'été".encode("cp1252"))
        for content, headers in (
            (body, {"Content-Type": "text/html; charset=windows-1252"}),
            (
                body.replace(b"<head>", b'<head><meta charset="windows-1252">'),
                {"Content-Type": "text/html"},
            ),
        ):
            page = await self.fetch(lambda _: html_response(content, **headers))
            assert "Un jardin d'été" in page.text

    async def test_follows_relative_redirects_up_to_limit(self):
        paths = []

        def respond(request):
            paths.append(request.url.path)
            if len(paths) <= 5:
                return httpx.Response(302, headers={"Location": f"next{len(paths)}"})
            return html_response()

        page = await self.fetch(respond)
        assert len(paths) == 6
        assert page.final_url == "https://article.test/next5"

    async def test_cookies_are_never_sent_between_redirects_or_jobs(self):
        paths = []

        def respond(request):
            paths.append(request.url.path)
            assert "cookie" not in request.headers
            if request.url.path == "/first":
                return httpx.Response(
                    302,
                    headers={
                        "Location": "/article",
                        "Set-Cookie": "session=owner-one; Path=/; Secure",
                    },
                )
            return html_response(**{"Set-Cookie": "session=owner-one; Path=/; Secure"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            fetcher = PageFetcher(client, WebpageConfig())
            await fetcher.fetch("https://article.test/first")
            await fetcher.fetch("https://article.test/second")
        assert paths == ["/first", "/article", "/second"]

    async def test_redirect_loop_stops_without_retrying(self):
        calls = 0

        def respond(_):
            nonlocal calls
            calls += 1
            return httpx.Response(302, headers={"Location": "/again?secret=hidden"})

        with pytest.raises(PageError, match="redirect") as caught:
            await self.fetch(respond)
        assert calls == 6
        assert "hidden" not in str(caught.value)

    @pytest.mark.parametrize(
        "response",
        (
            html_response(b"<html><body><script>loadArticle()</script></body></html>"),
            httpx.Response(200, headers={"Content-Type": "application/pdf"}),
            httpx.Response(200),
        ),
    )
    async def test_uses_keenable_for_unreadable_html_or_other_formats(self, response):
        url = "https://article.test/#/quickstart"
        requests = []

        def respond(request):
            requests.append(request)
            if len(requests) == 1:
                return response
            assert request.url.host == "api.keenable.ai"
            assert request.url.params["url"] == url
            assert request.url.params["live"] == "true"
            assert "X-Keenable-Title" in request.headers
            return httpx.Response(200, json={"content": "Rendered article"})

        assert (await self.fetch(respond, url)).text == "Rendered article"
        assert len(requests) == 2

    @pytest.mark.parametrize(
        ("initial_url", "location", "target"),
        [
            (
                "https://article.test/",
                "https://rendered.test/#/article",
                "https://rendered.test/#/article",
            ),
            (
                "https://article.test/#/folder%2Farticle",
                "/next",
                "https://article.test/next#/folder%2Farticle",
            ),
        ],
    )
    async def test_keenable_uses_the_public_target_after_redirects(
        self, initial_url, location, target
    ):
        def respond(request):
            if request.url.host == "api.keenable.ai":
                assert request.url.params["url"] == target
                return httpx.Response(200, json={"content": "Rendered article"})
            if request.url.host == "article.test" and request.url.path == "/":
                return httpx.Response(302, headers={"Location": location})
            return httpx.Response(200, headers={"Content-Type": "text/plain"})

        assert (await self.fetch(respond, initial_url)).text == "Rendered article"

    @pytest.mark.parametrize("headers", ({}, {"Content-Length": "1"}))
    async def test_stream_limit_ignores_absent_or_misleading_content_length(
        self, headers
    ):
        stream = Chunks(b"1234", b"5678", b"never read")
        response = httpx.Response(
            200, headers={"Content-Type": "text/html", **headers}, stream=stream
        )
        with pytest.raises(PageError, match="size"):
            await self.fetch(lambda _: response, max_bytes=7)
        assert stream.reads == 2
        assert stream.closed

    async def test_compressed_body_limit_counts_decoded_bytes(self):
        stream = Chunks(gzip.compress(b"x" * 100_000))
        response = httpx.Response(
            200,
            headers={
                "Content-Type": "text/html",
                "Content-Encoding": "gzip",
            },
            stream=stream,
        )
        with pytest.raises(PageError, match="size"):
            await self.fetch(lambda _: response, max_bytes=100)
        assert stream.closed

    async def test_extracts_gzip_html(self):
        page = await self.fetch(
            lambda _: html_response(
                gzip.compress(ARTICLE), **{"Content-Encoding": "gzip"}
            )
        )
        assert "fresh vegetables" in page.text

    async def test_timeout_covers_whole_redirect_and_body_attempt(self):
        streams = []

        async def respond(request):
            await asyncio.sleep(0.02)
            if request.url.path == "/start":
                return httpx.Response(302, headers={"Location": "/article"})
            stream = Chunks(ARTICLE, delay=0.02)
            streams.append(stream)
            return httpx.Response(
                200, headers={"Content-Type": "text/html"}, stream=stream
            )

        with pytest.raises(PageError, match="timed out"):
            await self.fetch(respond, timeout_seconds=0.05, retries=0)
        assert streams[0].closed

    @pytest.mark.parametrize(
        "failure", (httpx.ConnectTimeout("private data"), 429, 502, 503, 504)
    )
    async def test_transient_failures_retry_at_most_twice_with_bounded_backoff(
        self, failure
    ):
        calls = []

        def respond(_):
            calls.append(1)
            if isinstance(failure, Exception):
                raise failure
            return httpx.Response(failure, headers={"Retry-After": "9999"})

        with patch(
            "app.processing.webpage.fetcher.asyncio.sleep", new_callable=AsyncMock
        ) as sleep:
            with pytest.raises(PageError) as caught:
                await self.fetch(respond)
        assert len(calls) == 3
        assert sleep.await_count == 2
        assert all(0 <= call.args[0] <= 5 for call in sleep.await_args_list)
        assert "private data" not in str(caught.value)

    async def test_transient_status_can_recover_and_respects_retry_after(self):
        responses = iter(
            (httpx.Response(429, headers={"Retry-After": "2"}), html_response())
        )
        with patch(
            "app.processing.webpage.fetcher.asyncio.sleep", new_callable=AsyncMock
        ) as sleep:
            page = await self.fetch(lambda _: next(responses))
        assert "fresh vegetables" in page.text
        assert sleep.await_args.args[0] == 2

    @pytest.mark.parametrize(
        "failure", (404, 403, httpx.ConnectError("certificate", request=None))
    )
    async def test_permanent_errors_and_tls_failures_are_not_retried(self, failure):
        calls = []

        def respond(_):
            calls.append(1)
            if isinstance(failure, Exception):
                raise failure from ssl.SSLCertVerificationError("secret certificate")
            return httpx.Response(failure, text="private server content")

        with pytest.raises(PageError) as caught:
            await self.fetch(respond)
        assert len(calls) == 1
        assert "private" not in str(caught.value)

    @pytest.mark.parametrize(
        "error",
        (
            httpx.ConnectError("Connection failed"),
            httpx.ReadError("Connection closed"),
            httpx.RemoteProtocolError("Invalid response"),
        ),
    )
    async def test_network_errors_other_than_timeouts_are_not_retried(self, error):
        calls = []

        def respond(_):
            calls.append(1)
            raise error

        with patch(
            "app.processing.webpage.fetcher.asyncio.sleep", new_callable=AsyncMock
        ):
            with pytest.raises(PageError):
                await self.fetch(respond)
        assert len(calls) == 1

    @pytest.mark.parametrize(
        "url",
        (
            "ftp://example.org/file",
            "https:///missing",
            "http://user:pass@example.org/",
            "https://example.org:bad/",
            "https://example.org:-1/",
            "https://example.org:65536/",
        ),
    )
    async def test_invalid_urls_never_reach_http_transport(self, url):
        calls = []
        with pytest.raises(PageError):
            await self.fetch(lambda _: calls.append(1) or html_response(), url)
        assert calls == []

    @pytest.mark.parametrize(
        "location",
        (
            "ftp://article.test/file",
            "http://user:pass@article.test/",
            "http://article.test:65536/",
        ),
    )
    async def test_invalid_redirect_target_is_rejected_before_request(self, location):
        calls = []

        def respond(_):
            calls.append(1)
            return httpx.Response(302, headers={"Location": location})

        with pytest.raises(PageError):
            await self.fetch(respond)
        assert len(calls) == 1

    async def test_cancellation_closes_response(self):
        stream = Chunks(ARTICLE, delay=10)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"Content-Type": "text/html"}, stream=stream
                )
            )
        ) as client:
            task = asyncio.create_task(
                PageFetcher(client, WebpageConfig()).fetch("https://article.test/")
            )
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert stream.closed


class TestConfiguration:
    @pytest.mark.parametrize("value", ["", "nope", "flase"])
    def test_invalid_fallback_flag(self, monkeypatch, value):
        monkeypatch.setenv("KEENABLE_ENABLED", value)
        with pytest.raises(ValueError, match="KEENABLE_ENABLED"):
            WebpageConfig.from_env()

    async def test_environment_config_and_limits(self):
        with patch.dict(
            os.environ,
            {
                "PAGE_FETCH_TIMEOUT_SECONDS": "10",
                "PAGE_FETCH_MAX_REDIRECTS": "3",
                "PAGE_FETCH_MAX_BYTES": "1234",
                "PAGE_FETCH_RETRIES": "1",
            },
            clear=True,
        ):
            async with PageFetcher.open() as fetcher:
                assert fetcher.settings == WebpageConfig(10, 3, 1234, 1)
                assert "PersonalKnowledgeAgent" in fetcher.client.headers["User-Agent"]
        for settings in (
            {"retries": 3},
            {"max_redirects": 6},
            {"max_bytes": 0},
            {"timeout_seconds": float("nan")},
        ):
            with pytest.raises(ValueError):
                replace(WebpageConfig(), **settings)


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(422), "422"),
        (httpx.Response(200, text="upstream error"), "Invalid response"),
        (httpx.Response(200, json={"content": " "}), "No readable"),
        (
            httpx.Response(200, json={"content": "partial", "truncated": True}),
            "size limit",
        ),
    ],
)
async def test_bad_results_do_not_become_notes(response, error):
    def respond(request):
        if request.url.host == "api.keenable.ai":
            return response
        return httpx.Response(200, headers={"Content-Type": "text/plain"})

    with pytest.raises(PageError, match=error):
        await TestFetch().fetch(respond)
