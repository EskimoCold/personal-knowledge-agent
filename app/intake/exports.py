import base64
import json
from collections.abc import AsyncIterable, Mapping
from typing import Literal

from fastapi.responses import StreamingResponse


def _markdown_note(note: dict):
    yield f"\n## Note {note['id']}\n\n{note['kind']} · {note['status']}\n"
    if note["saved_at"]:
        yield f"\nSaved {note['saved_at']}\n"

    source_label = {
        "text": "Original text",
        "url": "URL",
        "image": "Caption",
        "audio": "Caption",
    }
    for label, value in (
        ("Bookmark title", note["bookmark_title"]),
        ("Title", note["page_title"]),
        ("File", note["document_name"]),
        (source_label[note["kind"]], note["value"]),
        ("Extracted text", note["text"] if note["text"] != note["value"] else None),
        ("Summary", note["summary"]),
        ("Generated tags", "\n".join(note["tags"])),
        ("Custom tags", "\n".join(note["custom_tags"])),
        ("Error", note["error"]),
    ):
        if value:
            # Indent every line as literal Markdown, including after CR-only breaks.
            literal = (
                value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\n    ")
            )
            yield f"\n**{label}**\n\n    {literal}\n"
    if note["image_base64"] is not None:
        yield f"\n![Photo](data:{note['image_media_type']};base64,{note['image_base64']})\n"
    if note["kind"] == "audio":
        yield f"\n[Recording](data:application/octet-stream;base64,{note['audio_base64']})\n"


def export_response(rows: AsyncIterable[Mapping], format: Literal["json", "md"]):
    async def content():
        yield "[\n" if format == "json" else "# Notebook\n"
        separator = ""
        encoder = json.JSONEncoder(ensure_ascii=False)
        async for row in rows:
            note = dict(row)
            image = note.pop("image_data")
            note["image_base64"] = (
                base64.b64encode(image).decode("ascii") if image is not None else None
            )
            audio = note.pop("audio_data", None)
            if audio is not None:
                note["audio_base64"] = base64.b64encode(audio).decode("ascii")
            if note["saved_at"] is not None:
                note["saved_at"] = note["saved_at"].isoformat()
            if format == "json":
                if separator:
                    yield separator
                for chunk in encoder.iterencode(note):
                    yield chunk
                separator = ",\n"
            else:
                for chunk in _markdown_note(note):
                    yield chunk
        if format == "json":
            yield "\n]\n"

    return StreamingResponse(
        content(),
        media_type="application/json" if format == "json" else "text/markdown",
        headers={
            "Content-Disposition": f'attachment; filename="notebook.{format}"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
