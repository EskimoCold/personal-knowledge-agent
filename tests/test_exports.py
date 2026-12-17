import base64
import json
from datetime import UTC, datetime

import pytest

from app.intake.exports import export_response


def note(**fields):
    return {
        "id": 13,
        "kind": "image",
        "value": "Расписание",
        "status": "ready",
        "text": "Расписание",
        "summary": "A timetable",
        "tags": ["travel"],
        "custom_tags": ["project"],
        "page_title": None,
        "bookmark_title": None,
        "document_name": None,
        "saved_at": datetime(2026, 12, 17, tzinfo=UTC),
        "error": None,
        "image_media_type": "image/png",
        "image_data": b"\x00\xff\xfe\r\n",
        **fields,
    }


async def download(format, *records):
    async def rows():
        for record in records:
            yield record

    response = export_response(rows(), format)
    chunks = [chunk async for chunk in response.body_iterator]
    return response, b"".join(
        chunk.encode() if isinstance(chunk, str) else chunk for chunk in chunks
    ).decode()


@pytest.mark.parametrize(
    ("format", "content_type"), [("json", "application/json"), ("md", "text/markdown")]
)
async def test_empty_collection_is_downloadable(format, content_type):
    response, body = await download(format)
    assert (
        response.headers["Content-Disposition"]
        == f'attachment; filename="notebook.{format}"'
    )
    assert response.headers["Content-Type"].startswith(content_type)
    assert response.headers["Cache-Control"] == "no-store"
    if format == "json":
        assert json.loads(body) == []
    else:
        assert body.strip() == "# Notebook"


async def test_json_preserves_metadata_content_and_binary_photos():
    photo = note()
    document = note(
        id=14,
        kind="text",
        status="queued",
        value="\nReport\t",
        document_name="report.md",
        text=None,
        summary=None,
        saved_at=None,
        image_data=None,
        image_media_type=None,
    )
    _, body = await download("json", photo, document)
    first, second = json.loads(body)
    assert (
        base64.b64decode(first.pop("image_base64"), validate=True)
        == photo["image_data"]
    )
    assert first == {
        key: ("2026-12-17T00:00:00+00:00" if key == "saved_at" else value)
        for key, value in photo.items()
        if key != "image_data"
    }
    assert second.pop("image_base64") is None
    assert second == {
        key: value for key, value in document.items() if key != "image_data"
    }


async def test_exports_preserve_bookmark_and_webpage_titles():
    record = note(
        kind="url",
        value="https://a.test",
        image_data=None,
        image_media_type=None,
        bookmark_title="Indigo bookmark",
        page_title="Example Domains",
    )
    _, body = await download("json", record)
    [saved] = json.loads(body)
    assert saved["bookmark_title"] == "Indigo bookmark"
    assert saved["page_title"] == "Example Domains"
    _, markdown = await download("md", record)
    assert "**Bookmark title**\n\n    Indigo bookmark" in markdown
    assert "**Title**\n\n    Example Domains" in markdown


async def test_markdown_preserves_fields_as_literal_text_and_inlines_original_photo():
    malicious = "~~~\r# heading\r\n\n<script>\n\n![remote](https://other.invalid/i)"
    data = note(
        value=malicious,
        page_title=malicious,
        document_name=malicious,
        summary=malicious,
        tags=[malicious],
        custom_tags=[malicious],
    )
    _, body = await download("md", data)
    assert (
        body.count("    ~~~\n    # heading\n    \n    <script>\n    \n    ![remote]")
        == 6
    )
    assert "\n<script>" not in body
    assert "\n![remote](" not in body
    assert "Расписание" in body
    encoded = base64.b64encode(data["image_data"]).decode()
    assert f"![Photo](data:image/png;base64,{encoded})" in body
    assert "2026-12-17T00:00:00+00:00" in body


async def test_audio_exports_preserve_the_recording_and_transcript():
    recording = note(
        kind="audio",
        value="Meeting",
        text="Review the agenda.",
        audio_data=b"OggS\x00\xff",
        image_data=None,
        image_media_type=None,
    )
    _, body = await download("json", recording)
    [exported] = json.loads(body)
    assert (
        base64.b64decode(exported["audio_base64"], validate=True)
        == recording["audio_data"]
    )
    _, body = await download("md", recording)
    assert "Meeting" in body and "Review the agenda." in body
    assert (
        f"[Recording](data:application/octet-stream;base64,{exported['audio_base64']})"
        in body
    )
