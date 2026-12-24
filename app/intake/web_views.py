from dataclasses import dataclass
from datetime import UTC
from html import escape
from math import isfinite
from pathlib import Path
from urllib.parse import quote, urlencode
from zoneinfo import ZoneInfo

from fastapi.responses import HTMLResponse

from app.notes.models import Note

NOTEBOOK_STYLE = Path(__file__).with_name("notebook.css").read_text(encoding="utf-8")
NOTE_TYPES = {"text": "Text", "url": "Link", "image": "Photo", "audio": "Audio"}


@dataclass(frozen=True)
class SearchExplanation:
    text: str
    sources: tuple[Note, ...] = ()
    reranked: bool = False


def page(title: str, content: str, *, status_code: int = 200) -> HTMLResponse:
    return HTMLResponse(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Personal Knowledge Agent</title>
<style>{NOTEBOOK_STYLE}</style>
</head>
<body>
{content}
</body>
</html>""",
        status_code=status_code,
        headers={
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "frame-ancestors 'none'",
        },
    )


HEADER = """
<header class="site-header">
  <div class="site-header-inner">
    <a class="brand" href="{root}/"><span aria-hidden="true">✳</span> Personal Knowledge Agent</a>
    {shortcut}
  </div>
</header>
"""

INPUT_SWITCHER = """
<div class="input-switcher" role="group" aria-label="What to save" hidden>
  <button type="button" aria-controls="text-form" aria-pressed="true">Text or link</button>
  {choices}
</div>
"""

NOTE_FORM = """
<form id="text-form" data-note-form data-note-path="{root}/notes/" method="post" action="{root}/api/notes">
  <label for="value">Note or link</label>
  <textarea id="value" name="value" rows="3"
    placeholder="Write something or paste a link…" required></textarea>
  <div class="form-actions">
    <button type="submit">Save note</button>
    <p role="status"></p>
  </div>
</form>
"""

PHOTO_FORM = """
<form id="photo-form" data-note-form data-note-path="{root}/notes/" method="post"
  action="{root}/api/photos" enctype="multipart/form-data">
  <div class="photo-picker">
    <label for="photo">Choose a photo</label>
    <input id="photo" name="photo" type="file" accept="image/jpeg,image/png" aria-describedby="photo-hint" required>
    <p id="photo-hint" class="hint">JPEG or PNG · Up to 8 MiB and 16 megapixels</p>
  </div>
  <label for="caption">Caption (optional)</label>
  <textarea id="caption" name="caption" rows="2" maxlength="12000"
    placeholder="Anything you want to remember about it?"></textarea>
  <div class="form-actions">
    <button type="submit">Save photo</button>
    <p role="status"></p>
  </div>
</form>
"""

DOCUMENT_FORM = """
<details>
  <summary>Import a document</summary>
  <form id="document-form" data-note-form data-note-path="{root}/notes/" method="post" action="{root}/api/documents">
    <label for="document">Document file</label>
    <input id="document" name="document" type="file" accept=".md,.markdown,.pdf,.docx" required aria-describedby="document-limit">
    <p class="hint" id="document-limit">Markdown, PDF with selectable text, or Word (.docx). Up to 8 MiB and 100,000 characters.</p>
    <div class="form-actions"><button type="submit">Import document</button><p role="status"></p></div>
  </form>
</details>
"""

BOOKMARK_FORM = """
<details>
  <summary>Import browser bookmarks</summary>
  <form id="bookmark-form" action="{root}/api/bookmarks" method="post">
    <label for="bookmarks">Bookmark HTML file</label>
    <input id="bookmarks" type="file" accept=".html,.htm,text/html" required aria-describedby="bookmark-limit">
    <p class="hint" id="bookmark-limit">Up to 8 MiB and 1,000 bookmark entries</p>
    <div class="form-actions"><button type="submit">Import bookmarks</button><p role="status"></p></div>
  </form>
</details>
"""

DATE_SCRIPT = """
<script>
  function showLocalDates() {
    const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
    if (!zone) return;
    const field = document.querySelector("[data-browser-zone]");
    if (field) {
      field.value = zone;
      document.getElementById("zone-label").textContent = zone;
    }
    const format = new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeZone: zone});
    for (const time of document.querySelectorAll("time[data-local-date]")) {
      time.textContent = format.format(new Date(time.dateTime));
    }
  }
  showLocalDates();
</script>
"""


AUDIO_FORM = """
<form id="audio-form" data-note-form data-note-path="{root}/notes/" method="post"
  action="{root}/api/audio" enctype="multipart/form-data">
  <div class="photo-picker">
    <label for="audio">Choose a recording</label>
    <input id="audio" name="audio" type="file" accept=".mp3,.ogg,.oga,.opus,.wav,.m4a,.flac,.webm" aria-describedby="audio-hint" required>
    <p id="audio-hint" class="hint">MP3, Ogg, WAV, M4A, FLAC or WebM · Up to 20 MiB and 10 minutes</p>
  </div>
  <label for="audio-caption">Caption (optional)</label>
  <textarea id="audio-caption" name="caption" rows="2" maxlength="12000"></textarea>
  <div class="form-actions">
    <button type="submit">Save recording</button>
    <p role="status"></p>
  </div>
</form>
"""

HOME_SCRIPT = """
<script>
  const forms = document.querySelectorAll("[data-note-form]");
  const switcher = document.querySelector(".input-switcher");
  const inputTypes = switcher?.querySelectorAll("button") ?? [];
  if (switcher) {
    for (const button of inputTypes) {
      button.addEventListener("click", () => {
        for (const choice of inputTypes) choice.setAttribute("aria-pressed", String(choice === button));
        for (const choice of inputTypes) {
          document.getElementById(choice.getAttribute("aria-controls")).hidden = choice !== button;
        }
      });
    }
    inputTypes[0].click();
    switcher.hidden = false;
  }

  for (const form of forms) {
    const button = form.querySelector("button");
    const status = form.querySelector("[role=status]");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      for (const choice of inputTypes) choice.disabled = true;
      status.textContent = "Saving…";
      try {
        const data = new FormData(form);
        const isUpload = form.enctype === "multipart/form-data";
        const file = data.get("document");
        const url = new URL(form.action);
        let headers = { "Content-Type": "application/json" };
        let body = JSON.stringify({ value: data.get("value") });
        if (file) {
          url.searchParams.set("filename", file.name);
          headers = { "Content-Type": "application/octet-stream", "X-PKA-Upload": "1" };
          body = file;
        } else if (isUpload) {
          headers = { "X-PKA-Upload": "1" };
          body = data;
        }
        const response = await fetch(url, { method: "POST", headers, body });
        const result = await response.json().catch(() => null);
        if (!response.ok) {
          status.textContent = typeof result?.detail === "string" ? result.detail : "Couldn't save. Try again.";
        } else if (result?.id) {
          window.location.assign(form.dataset.notePath + encodeURIComponent(result.id));
          return;
        } else {
          status.textContent = "Couldn't confirm the save. Check your recent notes.";
        }
      } catch {
        status.textContent = "Connection interrupted. Check your recent notes before retrying.";
      }
      button.disabled = false;
      for (const choice of inputTypes) choice.disabled = false;
    });
  }

  const bookmarks = document.getElementById("bookmark-form");
  bookmarks.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = bookmarks.querySelector("input").files[0];
    const status = bookmarks.querySelector("[role=status]");
    const button = bookmarks.querySelector("button");
    button.disabled = true;
    status.textContent = "Importing…";
    try {
      const response = await fetch(bookmarks.action, {
        method: "POST", headers: {"Content-Type": "application/octet-stream", "X-PKA-Upload": "1"}, body: file
      });
      const result = await response.json();
      if (!response.ok) {
        status.textContent = result.detail || "Couldn’t import bookmarks.";
        return;
      }
      status.textContent = `${result.added} added, ${result.already_saved} already saved, ${result.skipped} skipped.`;
      bookmarks.reset();
    } catch {
      status.textContent = "Couldn’t confirm the import. You can upload the same file again.";
      return;
    } finally {
      button.disabled = false;
    }
    // Refresh recent notes without rerunning a semantic search.
    const recent = document.getElementById("recent-results");
    if (recent) {
      try {
        const response = await fetch(location.href);
        if (!response.ok) return;
        const html = new DOMParser().parseFromString(await response.text(), "text/html");
        const list = html.getElementById("recent-results");
        if (list) {
          recent.replaceChildren(...list.childNodes);
          showLocalDates();
        }
      } catch {
        // The committed counts stay visible if refreshing the list fails.
      }
    }
  });

  const mode = document.getElementById("mode");
  if (mode) {
    const count = document.getElementById("result-count");
    const updateCount = () => { count.hidden = mode.value !== "semantic"; };
    mode.addEventListener("change", updateCount);
    window.addEventListener("pageshow", updateCount);
    updateCount();
  }
</script>
"""


def note_preview(note: Note) -> str:
    preview = note.summary or note.value or NOTE_TYPES[note.kind]
    return preview if len(preview) <= 160 else preview[:157] + "…"


def saved_date(note: Note, zone: ZoneInfo | None) -> str:
    if note.saved_at is None:
        return ""
    instant = note.saved_at.astimezone(UTC)
    date = instant.astimezone(zone or UTC).date().isoformat()
    local = " data-local-date" if zone is None else ""
    return f' · <time datetime="{instant.isoformat()}"{local}>{date} {escape(zone.key if zone else "UTC")}</time>'


def render_search_explanation(
    explanation: SearchExplanation, root: str, zone_query: str
) -> str:
    sources = ""
    if explanation.sources:
        links = "".join(
            f'<li><a href="{root}/notes/{note.id}{zone_query}">{escape(note.bookmark_title or note.page_title or note_preview(note))}</a></li>'
            for note in explanation.sources
        )
        sources = f"<h4>Sources</h4><ul>{links}</ul>"
    return f"""
    <section class="search-answer" aria-labelledby="answer-title">
      <h3 id="answer-title">Answer from your notes</h3>
      <p class="note-text">{escape(explanation.text)}</p>
      {sources}
    </section>"""


def render_home(
    notes: list[Note],
    q: str,
    *,
    root_path: str,
    result_limit: int,
    semantic_available: bool,
    semantic_selected: bool,
    photos_available: bool = False,
    audio_available: bool = False,
    search_error: str | None = None,
    explanation: SearchExplanation | None = None,
    answers_available: bool = False,
    tag: str = "",
    page_number: int = 1,
    has_next: bool = False,
    start: str = "",
    through: str = "",
    zone: ZoneInfo | None = None,
    date_error: str | None = None,
) -> HTMLResponse:
    root = quote(root_path.rstrip("/"))
    searching = bool(q.strip() or tag or start or through)
    ranked = bool(q.strip()) and semantic_selected
    zone_query = "?" + urlencode({"tz": zone.key}) if zone else ""
    reranked = explanation is not None and explanation.reranked
    rows = []
    ranking_hints = []
    has_similarity = False
    for index, note in enumerate(notes):
        distance = note.cosine_distance if ranked else None
        metadata = NOTE_TYPES[note.kind] + saved_date(note, zone)
        if note.status != "ready":
            metadata += f" · {escape(note.status.capitalize())}"
        top_match = ""
        if ranked and index == 0:
            top_match = '<span class="top-match">Top match</span> '
        if distance is not None and isfinite(distance):
            score_label = "Vector similarity" if reranked else "Similarity"
            metadata += f" · {score_label} {1 - distance:z.2f}"
            has_similarity = True
        heading = note.document_name or note.bookmark_title or note.page_title
        title = f"<strong>{escape(heading)}</strong><br>" if heading else ""
        if note.page_title and note.page_title != heading:
            title += f"{escape(note.page_title)}<br>"
        rows.append(
            '<li class="note-row">'
            f'<p class="note-meta">{top_match}{metadata}</p>'
            f'<a class="note-text" href="{root}/notes/{note.id}{zone_query}">{title}{escape(note_preview(note))}</a></li>'
        )

    if reranked:
        ranking_hints.append("The LLM reranks shortlisted notes with text.")
    if has_similarity:
        ranking_hints.append(
            "Similarity ranges from −1 to 1. Higher scores indicate closer vector matches."
        )
    ranking_hint = (
        f'<p class="hint">{" ".join(ranking_hints)}</p>' if ranking_hints else ""
    )
    title = "Search results" if searching else "Recent notes"
    empty = (
        "No matches. Try another description or keyword."
        if searching
        else "Your saved notes will appear here."
    )
    results = (
        f'<ul class="note-list">{"".join(rows)}</ul>' if rows else f"<p>{empty}</p>"
    )
    params = {"q": q, "tag": tag, "from": start, "through": through}
    if zone:
        params["tz"] = zone.key
    if search_error:
        keyword_query = escape(urlencode({**params, "mode": "keyword"}))
        results = (
            f'<p class="search-error" role="alert">{escape(search_error)} '
            f'<a href="{root}/?{keyword_query}#find">Try keyword search</a></p>'
        )
    elif not ranked and (page_number > 1 or has_next):
        params["mode"] = "semantic" if semantic_selected else "keyword"
        params["k"] = str(result_limit)
        links = []
        if page_number > 1:
            previous = escape(urlencode({**params, "page": page_number - 1}))
            links.append(f'<a rel="prev" href="{root}/?{previous}#find">Previous</a>')
        links.append(f'<span aria-current="page">Page {page_number}</span>')
        if has_next:
            following = escape(urlencode({**params, "page": page_number + 1}))
            links.append(f'<a rel="next" href="{root}/?{following}#find">Next</a>')
        results += (
            f'<nav class="pagination" aria-label="Note pages">{"".join(links)}</nav>'
        )
    mode_control = ""
    if semantic_available:
        meaning = " selected" if semantic_selected else ""
        keyword = "" if semantic_selected else " selected"
        limits = "".join(
            f'<option value="{value}"{" selected" if value == result_limit else ""}>{value}</option>'
            for value in range(1, 51)
        )
        mode_control = f"""
  <div class="search-options">
    <label for="mode">Match by
      <select id="mode" name="mode">
        <option value="semantic"{meaning}>Meaning</option>
        <option value="keyword"{keyword}>Keyword</option>
      </select>
    </label>
    <label for="k" id="result-count">Results
      <select id="k" name="k">{limits}</select>
    </label>
  </div>"""
    zone_name = escape(zone.key) if zone else "UTC"
    browser_zone = "" if zone else "data-browser-zone"
    answer_panel = (
        render_search_explanation(explanation, root, zone_query) if explanation else ""
    )
    date_alert = ""
    results_panel = f"""
    {answer_panel}
    <h3>{title}</h3>
    {ranking_hint}<div id="{"search-results" if searching else "recent-results"}">{results}</div>"""
    if date_error:
        date_alert = f'<p class="search-error" role="alert">{escape(date_error)}</p>'
        results_panel = ""
    query_hint = (
        "Try ‘What did I save about the blue door?’"
        if answers_available
        else "Try ‘a blue door’"
    )
    header = HEADER.format(root=root, shortcut='<a href="#find">Find a note ↓</a>')
    choices = "".join(
        f'<button type="button" aria-controls="{name}-form" aria-pressed="false">{name.title()}</button>'
        for name, enabled in (("photo", photos_available), ("audio", audio_available))
        if enabled
    )
    return page(
        "Notes",
        f"""{header}
<main class="notebook">
  <section class="composer" aria-labelledby="keep">
    <h1 id="keep">What do you want to keep?</h1>
    <p class="intro">Write a note, paste a link{", or add a photo" if photos_available else ""}.
      {"Find it later in your own words." if semantic_available else "Find it later by searching your notes."}</p>
    {INPUT_SWITCHER.format(choices=choices) if choices else ""}
    {NOTE_FORM.format(root=root)}
    {PHOTO_FORM.format(root=root) if photos_available else ""}
    {AUDIO_FORM.format(root=root) if audio_available else ""}
    {BOOKMARK_FORM.format(root=root)}
    {DOCUMENT_FORM.format(root=root)}
  </section>
  <section id="find" class="search" aria-labelledby="find-title">
    <h2 id="find-title">Find a note</h2>
    <form action="{root}/#find" method="get">
      <label for="q">Search your notes</label>
      <div class="search-row">
        <input type="search" id="q" name="q" value="{escape(q)}" maxlength="200" placeholder="{query_hint}">
        <button type="submit">Search</button>
      </div>{mode_control}
      <label class="tag-filter">Filter by tag
        <input type="search" name="tag" value="{escape(tag)}" maxlength="200" placeholder="Generated or custom tag">
      </label>
      <details {"open" if start or through or date_error else ""}><summary>Filter by save date</summary>
        {date_alert}
        <div class="search-options">
          <label>From <input type="date" name="from" value="{escape(start)}"></label>
          <label>Through <input type="date" name="through" value="{escape(through)}"></label>
          <input type="hidden" name="tz" value="{zone_name}" {browser_zone}>
          <span class="hint" id="zone-label">{zone_name}</span>
        </div>
      </details>
    </form>
    {results_panel}
    <p>Export all notes · <a href="{root}/api/export/json" download>JSON</a> · <a href="{root}/api/export/md" download>Markdown</a></p>
  </section>
</main>
{DATE_SCRIPT}{HOME_SCRIPT}""",
        status_code=422 if date_error else 503 if search_error else 200,
    )


DETAIL_SCRIPT = """
<script>
  for (const form of document.querySelectorAll("[data-method]")) {
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const method = form.dataset.method;
      if (method === "DELETE" && !window.confirm("Permanently delete this note?")) return;
      const body = method === "DELETE" ? {confirmed: true} : Object.fromEntries(new FormData(form));
      const button = form.querySelector("button");
      const status = form.querySelector("[role=status]");
      if (method === "PATCH" && form.elements.value.value === form.elements.value.defaultValue) {
        status.textContent = "No changes to save.";
        return;
      }
      button.disabled = true;
      status.textContent = "Saving…";
      try {
        const response = await fetch(form.getAttribute("action"), {
          method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
        });
        if (response.ok) {
          if (method === "DELETE") location.assign(form.dataset.home);
          else location.reload();
          return;
        }
        const result = await response.json();
        status.textContent = typeof result.detail === "string" ? result.detail : "Check the form and try again.";
      } catch {
        status.textContent = "Connection interrupted. Refresh to check the note.";
      }
      button.disabled = false;
    });
  }
</script>
"""


def render_note(
    note: Note, *, root_path: str, zone: ZoneInfo | None = None
) -> HTMLResponse:
    root = quote(root_path.rstrip("/"))
    header = HEADER.format(root=root, shortcut=f'<a href="{root}/">All notes</a>')
    extracted = note.text
    if note.kind == "image" and extracted:
        extracted = extracted.removeprefix(note.value).strip()
    note_id = note.id
    label = {
        "url": "Submitted link",
        "image": "Caption",
        "text": "Submitted text",
        "audio": "Caption",
    }
    fields = (
        ("Document", note.document_name),
        ("Bookmark title", note.bookmark_title),
        ("Webpage title", note.page_title),
        (label[note.kind], note.value),
        ("Extracted text", None if note.document_name else extracted),
        ("Summary", note.summary),
        ("Tags", ", ".join(note.tags)),
        ("Error", note.error),
    )
    sections = "".join(
        f'<h2>{label}</h2><p class="note-text">{escape(value)}</p>'
        for label, value in fields
        if value
    )
    zone_query = "?" + urlencode({"tz": zone.key}) if zone else ""
    refresh = (
        f' · <a href="{root}/notes/{note_id}{zone_query}">Refresh status</a>'
        if note.status in {"queued", "processing"}
        else ""
    )
    image = (
        f'<img src="{root}/notes/{note_id}/photo" alt="Uploaded photo">'
        if note.kind == "image"
        else ""
    )
    action = f"{root}/api/notes/{note_id}"
    tag_list = "".join(
        f'''<li><form method="post" action="{action}/tags" data-method="POST">
          <input type="hidden" name="action" value="remove">
          <input type="hidden" name="tag" value="{escape(tag)}">
          <span>{escape(tag)}</span>
          <button type="submit" aria-label="Remove {escape(tag)}">Remove</button>
          <span role="status"></span>
        </form></li>'''
        for tag in note.custom_tags
    )
    return page(
        f"Note {note_id}",
        f"""{header}
<main class="notebook detail">
  <h1>Note {note_id}</h1>
  <p class="note-meta">{NOTE_TYPES[note.kind]} · <strong>{escape(note.status.capitalize())}</strong>{saved_date(note, zone)}{refresh}</p>
  {image}
  {sections}
  <details class="edit-note">
    <summary>Edit note</summary>
    <form method="post" action="{action}" data-method="PATCH">
      <label for="edit-value">{label[note.kind]}</label>
      <textarea id="edit-value" name="value" rows="4" {"" if note.kind in ("image", "audio") else "required"}>
{escape(note.value)}</textarea>
      <div class="form-actions"><button type="submit">Save changes</button><span role="status"></span></div>
    </form>
  </details>
  <h2>Custom tags</h2>
  {f'<ul class="custom-tags">{tag_list}</ul>' if tag_list else ""}
  <form method="post" action="{action}/tags" data-method="POST">
    <input type="hidden" name="action" value="add">
    <label for="custom-tag">New tag</label>
    <div class="search-row"><input id="custom-tag" name="tag" required maxlength="200"><button type="submit">Add</button></div>
    <p role="status"></p>
  </form>
  <form class="delete-note" method="post" action="{action}" data-method="DELETE" data-home="{root}/">
    <button type="submit">Delete note</button><p role="status"></p>
  </form>
</main>{DATE_SCRIPT}{DETAIL_SCRIPT}""",
    )
