import json
from asyncio import CancelledError
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from app.intake import telegram
from app.notes.models import NoteInput

API = "https://telegram.test/botSECRET/"
DOWNLOAD = "/file/botSECRET/photos/file_0.jpg"


def photo_size(file_id, width=100, height=100, file_size=None):
    size = {"file_id": file_id, "width": width, "height": height}
    if file_size is not None:
        size["file_size"] = file_size
    return size


def photo_update(sender_id=42, chat_type="private", **details):
    return {
        "update_id": 10,
        "message": {
            "message_id": 110,
            "chat": {"id": sender_id, "type": chat_type},
            "from": {"id": sender_id},
            "photo": [photo_size("photo")],
            **details,
        },
    }


def telegram_result(result):
    return httpx.Response(200, json={"ok": True, "result": result})


@pytest.mark.parametrize("caption", ({}, {"caption": " /search notes "}))
async def test_photo_queues_detected_image_and_replies_after_saving(
    monkeypatch, caption
):
    monkeypatch.setenv("LOCAL_EMBEDDINGS_URL", "http://embeddings/v1/embeddings")
    with BytesIO() as data:
        Image.new("RGB", (5, 5)).save(data, "PNG")
        image = data.getvalue()
    db = Mock(enqueue=AsyncMock(return_value=7))
    requests = []

    def respond(request):
        requests.append(request.url.path)
        if request.url.path.endswith("/getFile"):
            assert json.loads(request.content) == {"file_id": "largest"}
            return telegram_result({"file_path": "photos/file_0.jpg"})
        if request.url.path == DOWNLOAD:
            assert request.method == "GET"
            assert request.url.host == "telegram.test"
            return httpx.Response(
                200, content=image, headers={"Content-Type": "image/jpeg"}
            )
        db.enqueue.assert_awaited_once_with(
            "42",
            NoteInput("image", caption.get("caption", "").strip(), image, "image/png"),
            telegram_message_id=110,
        )
        assert json.loads(request.content) == {
            "chat_id": 42,
            "text": "Received note #7. Check its status in the web app.",
        }
        return telegram_result({})

    update = photo_update(
        photo=[
            photo_size("largest", width=400, height=200),
            photo_size("too_big", width=500, height=500, file_size=20_000_000),
            photo_size("too_many_pixels", width=5000, height=5000, file_size=400),
            photo_size("lower_resolution"),
        ],
        **caption,
    )
    async with httpx.AsyncClient(
        base_url=API, transport=httpx.MockTransport(respond)
    ) as client:
        await telegram.handle_update(client, db, {42}, update)

    assert requests == ["/botSECRET/getFile", DOWNLOAD, "/botSECRET/sendMessage"]


@pytest.mark.parametrize(
    "update", (photo_update(sender_id=43), photo_update(chat_type="group"))
)
async def test_photo_from_unapproved_sender_or_group_makes_no_request(
    monkeypatch, update
):
    monkeypatch.setenv("LOCAL_EMBEDDINGS_URL", "http://embeddings/v1/embeddings")
    db = Mock(enqueue=AsyncMock())
    respond = Mock(side_effect=AssertionError("Unexpected Telegram request"))
    async with httpx.AsyncClient(
        base_url=API, transport=httpx.MockTransport(respond)
    ) as client:
        await telegram.handle_update(client, db, {42}, update)
    db.enqueue.assert_not_awaited()
    respond.assert_not_called()


async def test_photo_without_local_embeddings_does_not_download(monkeypatch):
    monkeypatch.delenv("LOCAL_EMBEDDINGS_URL", raising=False)
    db = Mock(enqueue=AsyncMock())

    def respond(request):
        assert request.url.path == "/botSECRET/sendMessage"
        assert "require local embeddings" in json.loads(request.content)["text"]
        return telegram_result({})

    async with httpx.AsyncClient(
        base_url=API, transport=httpx.MockTransport(respond)
    ) as client:
        await telegram.handle_update(client, db, {42}, photo_update())
    db.enqueue.assert_not_awaited()


async def test_unannounced_oversize_uses_smaller_variant(monkeypatch):
    monkeypatch.setenv("LOCAL_EMBEDDINGS_URL", "http://embeddings/v1/embeddings")
    image = BytesIO()
    Image.new("RGB", (10, 10)).save(image, "PNG")
    attempts = []

    def respond(request):
        if request.url.path.endswith("/getFile"):
            file_id = json.loads(request.content)["file_id"]
            attempts.append(file_id)
            if file_id == "large":
                return telegram_result({"file_path": "big.jpg", "file_size": 9_000_000})
            return telegram_result({"file_path": "small.png"})
        if request.method == "GET":
            assert request.url.path.endswith("/small.png")
            return httpx.Response(200, content=image.getvalue())
        return telegram_result({})

    update = photo_update(photo=[photo_size("small", 10, 10), photo_size("large")])
    db = Mock(enqueue=AsyncMock(return_value=7))
    async with httpx.AsyncClient(
        base_url=API, transport=httpx.MockTransport(respond)
    ) as client:
        await telegram.handle_update(client, db, {42}, update)
    assert attempts == ["large", "small"]
    assert db.enqueue.await_args.args[1].image == image.getvalue()


class OversizeStream(httpx.AsyncByteStream):
    def __init__(self):
        self.closed = False

    async def __aiter__(self):
        yield b"a" * 1024
        yield b"b"
        raise AssertionError("Read past the byte limit")

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize(
    "failure",
    (
        "update-size",
        "missing-path",
        "invalid-path",
        "file-size",
        "getfile-redirect",
        "download-redirect",
        "download-404",
        "content-length",
        "stream-size",
        "invalid-image",
    ),
)
async def test_permanent_photo_failure_advances_poll_and_hides_secrets(
    monkeypatch, tmp_path, caplog, failure
):
    monkeypatch.setenv("LOCAL_EMBEDDINGS_URL", "http://embeddings/v1/embeddings")
    monkeypatch.setattr(telegram, "MAX_IMAGE_BYTES", 1024)
    monkeypatch.setattr(telegram, "HEARTBEAT", tmp_path / "heartbeat")
    stream = OversizeStream()
    photo = photo_update(caption="PRIVATE_CAPTION")
    if failure == "update-size":
        photo["message"]["photo"][0]["file_size"] = 1025
    text = photo_update()
    text["update_id"] = 11
    text["message"]["message_id"] = 111
    del text["message"]["photo"]
    text["message"]["text"] = "next note"
    replies = []

    def respond(request):
        if request.url.path.endswith("/getUpdates"):
            offset = json.loads(request.content)["offset"]
            if offset == 0:
                return telegram_result([photo, text])
            assert offset == 12
            raise CancelledError
        if request.url.path == "/botSECRET/getFile":
            assert failure != "update-size"
            if failure == "getfile-redirect":
                return httpx.Response(
                    302, headers={"Location": "https://elsewhere.test/SECRET"}
                )
            if failure == "missing-path":
                return telegram_result({"other": "PRIVATE_RESPONSE"})
            if failure == "invalid-path":
                return telegram_result({"file_path": "photos/../PRIVATE_RESPONSE"})
            if failure == "file-size":
                return telegram_result(
                    {"file_path": "photos/file_0.jpg", "file_size": 1025}
                )
            return telegram_result({"file_path": "photos/file_0.jpg"})
        if request.url.path == DOWNLOAD:
            if failure == "download-redirect":
                return httpx.Response(
                    302, headers={"Location": "https://elsewhere.test/SECRET"}
                )
            if failure == "download-404":
                return httpx.Response(404, text="PRIVATE_RESPONSE")
            if failure == "content-length":
                return httpx.Response(
                    200, headers={"Content-Length": "1025"}, stream=stream
                )
            if failure == "stream-size":
                return httpx.Response(200, stream=stream)
            assert failure == "invalid-image"
            return httpx.Response(200, content=b"PRIVATE_RESPONSE")
        assert request.url.path == "/botSECRET/sendMessage"
        assert request.url.host == "telegram.test"
        replies.append(json.loads(request.content)["text"])
        return telegram_result({})

    db = Mock(enqueue=AsyncMock(return_value=7))
    async with httpx.AsyncClient(
        base_url=API, transport=httpx.MockTransport(respond), follow_redirects=True
    ) as client:
        with pytest.raises(CancelledError):
            await telegram.poll(client, db, {42})
    db.enqueue.assert_awaited_once_with(
        "42", NoteInput.from_text("next note"), telegram_message_id=111
    )
    assert len(replies) == 2
    assert "Could not accept that photo" in replies[0]
    assert replies[1] == "Received note #7. Check its status in the web app."
    if failure in {"content-length", "stream-size"}:
        assert stream.closed
    for private in ("SECRET", "PRIVATE_CAPTION", "PRIVATE_RESPONSE"):
        assert private not in caplog.text
        assert all(private not in reply for reply in replies)
