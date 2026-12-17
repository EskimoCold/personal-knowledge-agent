from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

NoteKind = Literal["text", "url", "image"]


def _note_text(value: str, *, required: bool = True, max_length: int = 12_000) -> str:
    value = value.strip()
    if (required and not value) or len(value) > max_length or "\0" in value:
        minimum = 1 if required else 0
        raise ValueError(
            f"Enter {minimum}–{max_length:,} characters without NUL bytes."
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("Enter valid Unicode text.") from None
    return value


def usable_title(value: object) -> str | None:
    if not isinstance(value, str) or "\0" in value:
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value.strip() or None


@dataclass(frozen=True)
class NoteInput:
    kind: NoteKind
    value: str
    image: bytes | None = None
    image_media_type: str | None = None

    @classmethod
    def from_text(cls, value: str) -> "NoteInput":
        value = _note_text(value)

        if value.lower().startswith(("https://", "http://")) and not any(
            char.isspace() for char in value
        ):
            try:
                url = urlsplit(value)
                if url.port == 0:
                    raise ValueError
            except ValueError:
                raise ValueError("Enter a valid HTTP or HTTPS URL.") from None
            if not url.hostname or url.username is not None:
                raise ValueError("Enter a valid HTTP or HTTPS URL without credentials.")
            return cls("url", value)

        return cls("text", value)

    @classmethod
    def from_photo(cls, caption: str, image: bytes, media_type: str) -> "NoteInput":
        return cls("image", _note_text(caption, required=False), image, media_type)


def validated_edit_value(kind: NoteKind, value: str) -> str:
    if kind == "url":
        link = NoteInput.from_text(value)
        if link.kind != "url":
            raise ValueError("Enter a valid HTTP or HTTPS URL.")
        return link.value
    return _note_text(value, required=kind != "image")


def custom_tag(value: str) -> str:
    return _note_text(value, max_length=200)


@dataclass(frozen=True)
class ProcessedNote:
    text: str
    summary: str | None
    tags: list[str]


@dataclass(frozen=True)
class Note:
    id: int
    kind: NoteKind
    value: str
    status: str
    text: str | None
    summary: str | None
    tags: list[str]
    error: str | None
    cosine_distance: float | None = None
    page_title: str | None = None
    saved_at: datetime | None = None
    custom_tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Job:
    id: int
    kind: NoteKind
    value: str
    claim_token: UUID
    image: bytes | None = None


@dataclass(frozen=True)
class Embedding:
    model: str
    values: list[float]
