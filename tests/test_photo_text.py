import asyncio
import json
import shutil
import sys
from base64 import b64decode
from io import BytesIO

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from app.processing import photo_text


@pytest.fixture(autouse=True)
def clear_provider_settings(monkeypatch):
    for name in (
        "PHOTO_OCR_LANGUAGES",
        "PHOTO_DESCRIPTION_URL",
        "PHOTO_DESCRIPTION_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def photo() -> bytes:
    image = Image.new("RGB", (850, 200), "white")
    ImageDraw.Draw(image).text(
        (60, 55),
        "MEETING ROOM",
        fill="black",
        font=ImageFont.load_default(size=70),
    )
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def mock_ollama(monkeypatch, respond):
    monkeypatch.setenv("PHOTO_DESCRIPTION_URL", "http://ollama:11434/api/generate")
    monkeypatch.setenv("PHOTO_DESCRIPTION_MODEL", "vision-model")
    client = httpx.AsyncClient

    def open_client(**options):
        assert options["trust_env"] is False
        assert options["follow_redirects"] is False
        return client(transport=httpx.MockTransport(respond), **options)

    monkeypatch.setattr(photo_text.httpx, "AsyncClient", open_client)


def description(text: str) -> httpx.Response:
    content = json.dumps({"response": text}).encode()
    return httpx.Response(200, stream=httpx.ByteStream(content))


async def test_providers_are_disabled_by_default(monkeypatch):
    monkeypatch.setenv("PHOTO_DESCRIPTION_MODEL", "vision-model")
    monkeypatch.setattr(photo_text, "_encode_photo", lambda _: pytest.fail("Decoded"))
    assert (
        await photo_text.enrich_photo(b"", " Original caption ") == " Original caption "
    )


@pytest.mark.parametrize("palette", [True, False])
async def test_transparent_text_stays_hidden_for_both_providers(monkeypatch, palette):
    source = Image.open(BytesIO(photo())).convert("RGB")
    if palette:
        source = source.quantize(colors=2)
        source.info["transparency"] = bytes(256)
    else:
        source.putalpha(0)
    output = BytesIO()
    source.save(output, format="PNG")
    received = []

    def respond(request):
        received.append(b64decode(json.loads(request.content)["images"][0]))
        return description("Blank page")

    async def recognize(image, languages):
        received.append(image)
        return ""

    mock_ollama(monkeypatch, respond)
    monkeypatch.setattr(photo_text, "_recognize", recognize)
    monkeypatch.setenv("PHOTO_OCR_LANGUAGES", "eng")
    assert (
        await photo_text.enrich_photo(output.getvalue(), "")
        == "Photo description: Blank page"
    )
    assert len(received) == 2
    for data in received:
        with Image.open(BytesIO(data)) as decoded:
            assert decoded.getextrema() == ((255, 255),) * 3


async def test_description_sends_oriented_photo_without_metadata(monkeypatch):
    image = Image.new("RGB", (90, 30), "blue")
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "private EXIF description"
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Comment", "private PNG comment")
    output = BytesIO()
    image.save(output, format="PNG", exif=exif, pnginfo=metadata)

    def respond(request):
        assert request.method == "POST"
        assert request.url == httpx.URL("http://ollama:11434/api/generate")
        assert b"My private caption" not in request.content
        body = json.loads(request.content)
        assert body["model"] == "vision-model"
        assert body["stream"] is False
        [encoded_image] = body["images"]
        jpeg = b64decode(encoded_image, validate=True)
        assert b"private" not in jpeg
        with Image.open(BytesIO(jpeg)) as submitted:
            assert submitted.size == (30, 90)
            assert not submitted.getexif()
            assert "comment" not in submitted.info
        return description(" A blue rectangle. ")

    mock_ollama(monkeypatch, respond)
    text = await photo_text.enrich_photo(output.getvalue(), "My private caption")
    assert text == "My private caption\n\nPhoto description: A blue rectangle."


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Tesseract is unavailable"
)
@pytest.mark.parametrize(
    ("respond", "expected"),
    [
        (
            lambda _: description("A white placard."),
            "Room sign\n\nPhoto description: A white placard.\n\nPhoto OCR: MEETING ROOM",
        ),
        (
            lambda _: httpx.Response(503),
            "Room sign\n\nPhoto OCR: MEETING ROOM",
        ),
    ],
)
async def test_real_ocr_is_independent_of_description(monkeypatch, respond, expected):
    monkeypatch.setenv("PHOTO_OCR_LANGUAGES", "eng")
    mock_ollama(monkeypatch, respond)
    assert await photo_text.enrich_photo(photo(), "Room sign") == expected


async def test_missing_ocr_does_not_discard_description(monkeypatch):
    monkeypatch.setenv("PHOTO_OCR_LANGUAGES", "eng")

    async def missing(*_, **__):
        raise FileNotFoundError("tesseract")

    monkeypatch.setattr(photo_text.asyncio, "create_subprocess_exec", missing)
    mock_ollama(monkeypatch, lambda _: description("A white placard."))
    assert (
        await photo_text.enrich_photo(photo(), "")
        == "Photo description: A white placard."
    )


@pytest.mark.parametrize("kind", ["redirect", "blank", "oversize", "invalid"])
async def test_unusable_description_preserves_caption(monkeypatch, kind):
    responses = {
        "redirect": lambda: httpx.Response(
            302, headers={"Location": "http://another-host.test/api/generate"}
        ),
        "blank": lambda: description(" \n\t "),
        "oversize": lambda: description("x" * photo_text.MAX_DESCRIPTION_BODY_BYTES),
        "invalid": lambda: httpx.Response(
            200, stream=httpx.ByteStream(b"invalid JSON")
        ),
    }

    def respond(request):
        assert request.url.host == "ollama"
        return responses[kind]()

    mock_ollama(monkeypatch, respond)
    assert await photo_text.enrich_photo(photo(), "Caption") == "Caption"


async def test_cancelled_ocr_is_killed_and_reaped(monkeypatch):
    monkeypatch.setenv("PHOTO_OCR_LANGUAGES", "eng")
    create_process = asyncio.create_subprocess_exec
    started = asyncio.get_running_loop().create_future()

    async def start_slow_process(*args, **options):
        assert args == ("tesseract", "stdin", "stdout", "-l", "eng")
        process = await create_process(
            sys.executable, "-c", "import time; time.sleep(60)", **options
        )
        started.set_result(process)
        return process

    monkeypatch.setattr(
        photo_text.asyncio, "create_subprocess_exec", start_slow_process
    )
    enrichment = asyncio.create_task(photo_text.enrich_photo(photo(), "Caption"))
    try:
        process = await asyncio.wait_for(started, timeout=5)
    finally:
        enrichment.cancel()
        with pytest.raises(asyncio.CancelledError):
            await enrichment
    assert process.returncode is not None


async def test_excessive_ocr_output_is_discarded_and_process_reaped(monkeypatch):
    monkeypatch.setenv("PHOTO_OCR_LANGUAGES", "eng")
    create_process = asyncio.create_subprocess_exec
    process = None

    async def start_noisy_process(*args, **options):
        nonlocal process
        process = await create_process(
            sys.executable,
            "-c",
            "import sys, time; sys.stdout.write('x' * 262144); time.sleep(60)",
            **options,
        )
        return process

    monkeypatch.setattr(
        photo_text.asyncio, "create_subprocess_exec", start_noisy_process
    )
    assert (
        await asyncio.wait_for(photo_text.enrich_photo(photo(), "Caption"), 5)
        == "Caption"
    )
    assert process is not None and process.returncode is not None
