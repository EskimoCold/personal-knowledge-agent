import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from urllib.parse import urlsplit
from uuid import UUID

from app.notes.audio import audio_format

NoteKind = Literal["text", "url", "image", "audio"]
MAX_DOCUMENT_CHARS = 100_000
LINK = re.compile(r'\bhttps?://[^\s<>"“”«»`|\u200b\ufeff]*', re.IGNORECASE)


def link_target(value: str) -> str | None:
    """Keep the original message in the note, but fetch only its first link."""
    match = LINK.search(value)
    if not match:
        return None
    # Separate adjacent links while retaining URLs nested in query values or paths.
    target = re.split(r"[^\w/=](?=https?://)", match.group(), maxsplit=1, flags=re.I)[0]
    if re.match(r"https?://[^/?#]*@", target, re.I):
        raise ValueError("Enter a valid HTTP or HTTPS URL without credentials.")
    # Stop at closing prose or Markdown delimiters, keeping balanced URL paths and IPv6.
    brackets = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for index, char in enumerate(target):
        if char in brackets:
            stack.append(brackets[char])
        elif char in ")]}" and (not stack or stack.pop() != char):
            target = target[:index]
            break
    if target != value:
        target = target.rstrip(".,!?;:…'’，。！？；：")
    try:
        url = urlsplit(target)
        if url.port == 0:
            raise ValueError
    except ValueError:
        raise ValueError("Enter a valid HTTP or HTTPS URL.") from None
    if not url.hostname or url.username is not None:
        raise ValueError("Enter a valid HTTP or HTTPS URL without credentials.")
    return target


def _note_text(
    value: str,
    *,
    required: bool = True,
    max_length: int = 12_000,
    preserve_whitespace: bool = False,
) -> str:
    if not preserve_whitespace:
        value = value.strip()
    if (required and not value.strip()) or len(value) > max_length or "\0" in value:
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
    document_name: str | None = None
    audio: bytes | None = None

    @classmethod
    def from_text(cls, value: str) -> "NoteInput":
        value = _note_text(value)
        return cls("url" if link_target(value) else "text", value)

    @classmethod
    def from_document(cls, filename: str, text: str) -> "NoteInput":
        value = _note_text(
            text, max_length=MAX_DOCUMENT_CHARS, preserve_whitespace=True
        )
        return cls("text", value, document_name=filename)

    @classmethod
    def from_photo(cls, caption: str, image: bytes, media_type: str) -> "NoteInput":
        return cls("image", _note_text(caption, required=False), image, media_type)

    @classmethod
    def from_audio(cls, caption: str, audio: bytes) -> "NoteInput":
        audio_format(audio)
        return cls("audio", _note_text(caption, required=False), audio=audio)


def validated_edit_value(
    kind: NoteKind, value: str, document_name: str | None = None
) -> str:
    if document_name is not None:
        return NoteInput.from_document(document_name, value).value
    if kind == "url":
        link = NoteInput.from_text(value)
        if link.kind != "url":
            raise ValueError("Enter a valid HTTP or HTTPS URL.")
        return link.value
    return _note_text(value, required=kind not in ("image", "audio"))


def custom_tag(value: str) -> str:
    return _note_text(value, max_length=200)


@dataclass(frozen=True)
class ProcessedNote:
    text: str
    summary: str | None
    tags: list[str]
    passages: list[tuple[int, "Embedding"]] = field(default_factory=list)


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
    document_name: str | None = None
    bookmark_title: str | None = None
    match_start: int | None = None


@dataclass(frozen=True)
class Job:
    id: int
    kind: NoteKind
    value: str
    claim_token: UUID
    image: bytes | None = None
    audio: bytes | None = None


@dataclass(frozen=True)
class Embedding:
    model: str
    values: list[float]
