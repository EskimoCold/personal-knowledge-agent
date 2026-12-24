from functools import partial

import httpx

from app.notes.models import NoteInput, ProcessedNote, link_target, usable_title
from app.processing.exceptions import ProcessingError
from app.processing.inference import NoteSummarizer, run_native
from app.processing.webpage.exceptions import PageError
from app.processing.webpage.fetcher import PageFetcher
from app.processing.webpage.youtube import video_id


async def extract_source(
    note: NoteInput, fetcher: PageFetcher | None = None
) -> tuple[str, str | None]:
    if note.kind == "url":
        url = link_target(note.value)
        if not url:
            raise ProcessingError("Enter a valid HTTP or HTTPS URL.")
        try:
            if fetcher is None:
                async with PageFetcher.open() as owned_fetcher:
                    page = await owned_fetcher.fetch(url)
            else:
                page = await fetcher.fetch(url)
        except PageError as exc:
            raise ProcessingError(str(exc)) from None
        return page.text, usable_title(page.title)

    return note.value, None


async def process(
    note: NoteInput,
    fetcher: PageFetcher | None = None,
    summarizer: NoteSummarizer | None = None,
    *,
    extracted_text: str | None = None,
) -> ProcessedNote:
    if extracted_text is None:
        text, _ = await extract_source(note, fetcher)
    else:
        text = extracted_text
    if note.kind == "url" and video_id(httpx.URL(link_target(note.value) or "")):
        # A title alone cannot support a summary of the video.
        return ProcessedNote(text=text, summary=None, tags=[])
    if summarizer is None:
        raise ProcessingError("Local summarizer is not configured.")
    options = {"article": True} if note.kind == "url" else {}
    summary, tags = await run_native(partial(summarizer.summarize, text, **options))
    return ProcessedNote(text=text, summary=summary, tags=tags)
