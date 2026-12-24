from html.parser import HTMLParser

from app.notes.models import NoteInput, link_target, usable_title

MAX_BOOKMARK_BYTES = 8 * 1024 * 1024
MAX_BOOKMARK_ENTRIES = 1000


class BookmarkLimitError(ValueError):
    pass


class BookmarkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.header = False
        self.depth = 0
        self.complete = False
        self.entries: list[tuple[NoteInput, str | None]] = []
        self.skipped = 0
        self.href: str | None = None
        self.name: list[str] = []

    def handle_decl(self, decl: str) -> None:
        if decl.casefold().split() == ["doctype", "netscape-bookmark-file-1"]:
            self.header = True

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"a", "dt", "dd", "dl"}:
            self.finish_entry()
        if tag == "dl":
            if not self.header or self.complete:
                raise ValueError("Choose a complete browser bookmark HTML export.")
            self.depth += 1
        elif tag == "a" and self.depth:
            if len(self.entries) + self.skipped >= MAX_BOOKMARK_ENTRIES:
                raise BookmarkLimitError("Import up to 1,000 bookmark entries.")
            self.href = dict(attrs).get("href") or ""

    def handle_endtag(self, tag: str) -> None:
        if tag in {"a", "dt", "dd", "dl"}:
            self.finish_entry()
        if tag == "dl":
            if not self.depth:
                raise ValueError("Unexpected end of bookmark list.")
            self.depth -= 1
            self.complete = self.depth == 0

    def handle_data(self, data: str) -> None:
        if self.href is not None:
            self.name.append(data)

    def finish_entry(self) -> None:
        if self.href is None:
            return
        try:
            note = NoteInput.from_text(self.href)
        except ValueError:
            note = None
        if note is None or link_target(note.value) != note.value:
            self.skipped += 1
        else:
            self.entries.append((note, usable_title("".join(self.name))))
        self.href = None
        self.name.clear()


def parse_bookmarks(
    data: bytes | bytearray,
) -> tuple[list[tuple[NoteInput, str | None]], int]:
    if len(data) > MAX_BOOKMARK_BYTES:
        raise BookmarkLimitError("Import a bookmark file up to 8 MiB.")
    parser = BookmarkParser()
    try:
        parser.feed(data.decode("utf-8-sig"))
        parser.close()
    except (UnicodeDecodeError, AssertionError) as exc:
        raise ValueError("Choose a valid UTF-8 bookmark HTML export.") from exc
    if not parser.complete:
        raise ValueError("Choose a complete browser bookmark HTML export.")
    return parser.entries, parser.skipped
