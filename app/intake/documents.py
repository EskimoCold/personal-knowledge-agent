import subprocess
import tempfile
import zlib
from io import BytesIO
from pathlib import PurePath
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from app.notes.models import MAX_DOCUMENT_CHARS

MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
_TEXT_LIMIT = f"Import a document with at most {MAX_DOCUMENT_CHARS:,} characters."
_INVALID_DOCX = "Choose a complete, readable Word document (.docx)."
_WORD_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"
)
_TYPES_NS = "{http://schemas.openxmlformats.org/package/2006/content-types}"
_WORD_NAMESPACES = (
    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}",
    "{http://purl.oclc.org/ooxml/wordprocessingml/main}",
)


class DocumentLimitError(ValueError):
    pass


class _WordTree(ET.TreeBuilder):
    def __init__(self) -> None:
        super().__init__()
        self.elements = 0
        self.depth = 0

    def start(self, tag, attrs):
        self.elements += 1
        self.depth += 1
        if self.elements > 200_000 or self.depth > 128:
            raise DocumentLimitError("The document structure is too large to import.")
        return super().start(tag, attrs)

    def end(self, tag):
        self.depth -= 1
        return super().end(tag)

    def doctype(self, name, pubid, system):
        raise ValueError(_INVALID_DOCX)


def _word_part(archive: ZipFile, name: str) -> ET.Element:
    info = archive.getinfo(name)
    if info.file_size > MAX_DOCUMENT_BYTES:
        raise DocumentLimitError("Each unpacked Word XML part must be at most 8 MiB.")
    if info.compress_type not in (ZIP_DEFLATED, ZIP_STORED) or info.flag_bits & 1:
        raise ValueError(_INVALID_DOCX)
    with archive.open(info) as part:
        return ET.parse(part, parser=ET.XMLParser(target=_WordTree())).getroot()


def _docx_text(data: bytes) -> str:
    try:
        with ZipFile(BytesIO(data)) as archive:
            types = _word_part(archive, "[Content_Types].xml")
            parts = [
                entry.get("PartName", "")
                for entry in types.findall(f"{_TYPES_NS}Override")
                if entry.get("ContentType") == _WORD_TYPE
            ]
            if (
                types.tag != f"{_TYPES_NS}Types"
                or len(parts) != 1
                or not parts[0].startswith("/")
            ):
                raise ValueError(_INVALID_DOCX)
            root = _word_part(archive, parts[0][1:])
    except (
        BadZipFile,
        EOFError,
        LookupError,
        UnicodeError,
        ET.ParseError,
        RuntimeError,
        zlib.error,
    ) as exc:
        raise ValueError(_INVALID_DOCX) from exc

    for ns in _WORD_NAMESPACES:
        if root.tag == f"{ns}document":
            break
    else:
        raise ValueError(_INVALID_DOCX)
    body = root.find(f"{ns}body")
    if body is None:
        raise ValueError(_INVALID_DOCX)

    inline_characters = {
        f"{ns}tab": "\t",
        f"{ns}br": "\n",
        f"{ns}cr": "\n",
        f"{ns}noBreakHyphen": "\u2011",
        f"{ns}softHyphen": "\u00ad",
    }
    fragments: list[str] = []
    for element in body.iter():
        if element.tag == f"{ns}p":
            fragments.append("\n")
        elif element.tag == f"{ns}r":
            for field in element:
                if field.tag == f"{ns}t":
                    fragments.append(field.text or "")
                elif field.tag in inline_characters:
                    fragments.append(inline_characters[field.tag])
    return "".join(fragments).removeprefix("\n")


def _pdf_text(data: bytes) -> str:
    if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
        raise ValueError("Choose a complete PDF file.")
    # Four bytes per UTF-8 character plus room for Poppler's final line breaks.
    output_limit = MAX_DOCUMENT_CHARS * 4 + 16
    with tempfile.TemporaryFile() as output:
        try:
            result = subprocess.run(
                [
                    "prlimit",
                    "--as=536870912",
                    "--cpu=6",
                    f"--fsize={output_limit}",
                    "--",
                    "pdftotext",
                    "-enc",
                    "UTF-8",
                    "-nopgbrk",
                    "-",
                    "-",
                ],
                input=data,
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("This PDF took too long to read.") from exc
        except OSError as exc:
            raise ValueError("PDF import is unavailable on this server.") from exc
        if output.tell() >= output_limit:
            raise DocumentLimitError(_TEXT_LIMIT)
        if result.returncode:
            raise ValueError("Choose a readable, unlocked PDF with selectable text.")
        output.seek(0)
        text = output.read().decode("utf-8").rstrip("\r\n")
    if not text.strip():
        raise ValueError("Choose a PDF with selectable text.")
    return text


def extract_document(filename: str, data: bytes) -> str:
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentLimitError("Import a document up to 8 MiB.")
    suffix = PurePath(filename).suffix.lower()
    if suffix in (".md", ".markdown"):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Choose a Markdown document encoded in UTF-8.") from exc
    elif suffix == ".docx":
        text = _docx_text(data)
    elif suffix == ".pdf":
        text = _pdf_text(data)
    else:
        raise ValueError("Choose a Markdown (.md, .markdown), PDF or DOCX file.")
    if len(text) > MAX_DOCUMENT_CHARS:
        raise DocumentLimitError(_TEXT_LIMIT)
    if not text.strip() or "\0" in text:
        raise ValueError(
            "Choose a document containing readable text without NUL bytes."
        )
    return text
