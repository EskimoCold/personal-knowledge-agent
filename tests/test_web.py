import asyncio
import json
import re
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from html import unescape
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.intake import web
from app.notes.models import Note
from app.processing.exceptions import SearchUnavailable
from app.processing.inference import LocalInference
from app.processing.model_config import ModelConfig
from app.processing.search import SearchResult
from app.processing.search_client import SearchClient
from app.processing.search_config import MAX_SEARCH_CANDIDATES, MAX_SOURCE_CHARS
from app.processing.search_service import create_search_app


class TestWeb:
    @pytest.fixture(autouse=True)
    def web_dependencies(self, monkeypatch):
        self.db = SimpleNamespace(
            list_notes=AsyncMock(return_value=[]),
            get_note=AsyncMock(),
            get_photo=AsyncMock(return_value=None),
            enqueue=AsyncMock(return_value=23),
            search_similar=AsyncMock(return_value=[]),
        )
        self.embedder = None
        self.search_client = None

        @asynccontextmanager
        async def open_postgres():
            yield self.db

        @asynccontextmanager
        async def open_embedder():
            yield self.embedder

        @asynccontextmanager
        async def open_search_client():
            yield self.search_client

        monkeypatch.setattr(web, "open_postgres", open_postgres)
        monkeypatch.setattr(web, "open_embedder", open_embedder)
        monkeypatch.setattr(web, "open_search_client", open_search_client)
        monkeypatch.setenv("PKA_WEB_USERS", '{"101":"first","202":"second"}')
        self.auth = ("101", "first")

    @pytest.mark.parametrize(
        ("day", "zone", "start", "hours"),
        [
            ("2026-12-15", "Europe/Moscow", "2026-12-14T21:00:00+00:00", 24),
            ("2026-03-08", "America/New_York", "2026-03-08T05:00:00+00:00", 23),
            ("2026-11-01", "America/New_York", "2026-11-01T04:00:00+00:00", 25),
        ],
    )
    def test_local_day_bounds(self, day, zone, start, hours):
        with TestClient(web.app) as client:
            response = client.get(
                "/", params={"from": day, "through": day, "tz": zone}, auth=self.auth
            )
        assert response.status_code == 200
        bounds = self.db.list_notes.await_args.kwargs
        assert bounds["saved_from"] == datetime.fromisoformat(start)
        assert (
            bounds["saved_before"] - bounds["saved_from"]
        ).total_seconds() == 3600 * hours

    @pytest.mark.parametrize(
        "params",
        [
            {"from": "yesterday"},
            {"tz": "no/such"},
            {"tz": ""},
            {"from": "2026-12-15", "through": "2026-12-14"},
            {"through": "9999-12-31"},
        ],
    )
    def test_invalid_date_range(self, params):
        with TestClient(web.app) as client:
            response = client.get("/", params=params, auth=self.auth)
        assert response.status_code == 422
        assert response.headers["content-type"].startswith("text/html")
        assert "<details open><summary>Filter by save date" in response.text
        assert 'role="alert"' in response.text
        assert "No matches." not in response.text
        self.db.list_notes.assert_not_awaited()

    @pytest.mark.parametrize("mode", ["keyword", "semantic"])
    def test_reversed_dates_keep_the_search_form_and_skip_retrieval(self, mode):
        self.embedder = SimpleNamespace(embed=AsyncMock())
        params = {
            "q": 'A & "B"',
            "mode": mode,
            "k": 3,
            "from": "2026-12-19",
            "through": "2026-12-17",
            "tz": "Europe/Moscow",
        }
        with TestClient(web.app) as client:
            response = client.get("/", params=params, auth=self.auth)
        assert response.status_code == 422
        assert "From must be on or before Through." in response.text
        assert 'value="A &amp; &quot;B&quot;"' in response.text
        assert f'<option value="{mode}" selected>' in response.text
        assert '<option value="3" selected>' in response.text
        for field in ("from", "through", "tz"):
            assert f'name="{field}" value="{params[field]}"' in response.text
        assert "Try keyword search" not in response.text
        self.db.list_notes.assert_not_awaited()
        self.db.search_similar.assert_not_awaited()
        self.embedder.embed.assert_not_awaited()

    def test_bookmark_and_webpage_titles_appear_in_results_and_detail(self):
        note = Note(
            12,
            "url",
            "https://a.test",
            "ready",
            "Text",
            "Summary",
            [],
            None,
            bookmark_title="Indigo <bookmark>",
            page_title="Example & Domains",
        )
        self.db.list_notes.return_value = [note]
        self.db.get_note.return_value = note
        with TestClient(web.app) as client:
            for path in ("/", "/notes/12"):
                page = client.get(path, auth=self.auth).text
                assert "Indigo &lt;bookmark&gt;" in page
                assert "Example &amp; Domains" in page

    def test_escaped_title_and_save_time_in_results_and_detail(self):
        note = Note(
            12,
            "url",
            "https://a.test",
            "queued",
            None,
            None,
            [],
            None,
            page_title="Research & <draft>",
            saved_at=datetime(2026, 12, 14, 21, 15, tzinfo=UTC),
        )
        self.db.list_notes.return_value = [note]
        self.db.get_note.return_value = note
        with TestClient(web.app) as client:
            for path in ("/", "/notes/12"):
                response = client.get(
                    path, params={"tz": "Europe/Moscow"}, auth=self.auth
                )
                assert "Research &amp; &lt;draft&gt;" in response.text
                assert "2026-12-15" in response.text
                assert "https://a.test" in response.text

    def test_import_document_preserves_long_text_filename_and_scope(self):
        value = "    a document line\n" * 800
        with TestClient(web.app) as client:
            response = client.post(
                "/api/documents",
                params={"filename": "Paper.md"},
                auth=self.auth,
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-PKA-Upload": "1",
                },
                content=value.encode(),
            )
            assert response.status_code == 201 and response.json() == {"id": 23}
            with_long_text = client.post(
                "/api/notes", auth=self.auth, json={"value": value}
            )
            assert with_long_text.status_code == 422
            home = client.get("/", auth=self.auth).text
            for path in ("/api/documents", "/api/export/json", "/api/export/md"):
                assert path in home
        owner, saved = self.db.enqueue.await_args.args
        assert (owner, saved.kind, saved.value, saved.document_name) == (
            "101",
            "text",
            value,
            "Paper.md",
        )

    def test_document_editor_preserves_leading_blank_line(self):
        value = "\n    indented Markdown\r\n"
        self.db.get_note.return_value = Note(
            23, "text", value, "queued", None, None, [], None, document_name="code.md"
        )
        with TestClient(web.app) as client:
            detail = client.get("/notes/23", auth=self.auth).text
        # The HTML parser consumes the first newline after the opening textarea tag.
        assert f"required>\n{value}</textarea>" in detail

    @pytest.mark.parametrize(
        ("filename", "content", "expected"),
        [
            ("file.md", b"x" * 100001, 413),
            ("file.md", b"x" * (8 * 1024**2 + 1), 413),
            ("../file.md", b"body", 422),
            ("file.doc", b"body", 422),
            ("file.md", b"   ", 422),
        ],
    )
    def test_invalid_document_does_not_enqueue(self, filename, content, expected):
        with TestClient(web.app) as client:
            response = client.post(
                "/api/documents",
                params={"filename": filename},
                auth=self.auth,
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-PKA-Upload": "1",
                },
                content=content,
            )
        assert response.status_code == expected
        self.db.enqueue.assert_not_awaited()

    async def test_interrupted_document_does_not_enqueue(self):
        from fastapi import HTTPException, Request

        request = Request(
            {
                "type": "http",
                "headers": [
                    (b"x-pka-upload", b"1"),
                    (b"content-type", b"application/octet-stream"),
                ],
                "state": {"db": self.db},
            },
            AsyncMock(
                side_effect=[
                    {
                        "type": "http.request",
                        "body": b"# Valid prefix",
                        "more_body": True,
                    },
                    {"type": "http.disconnect"},
                ]
            ),
        )
        with pytest.raises(HTTPException) as error:
            await web.import_document(request, "101", "report.md")
        assert error.value.status_code == 422
        self.db.enqueue.assert_not_awaited()

    async def test_interrupted_bookmark_upload(self):
        from fastapi import HTTPException, Request

        db = SimpleNamespace(import_bookmarks=AsyncMock())
        receive = AsyncMock(
            side_effect=[
                {
                    "type": "http.request",
                    "body": b"<!DOCTYPE NETSCAPE-Bookmark-file-1><dl></dl>",
                    "more_body": True,
                },
                {"type": "http.disconnect"},
            ]
        )
        request = Request(
            {
                "type": "http",
                "headers": [
                    (b"x-pka-upload", b"1"),
                    (b"content-type", b"application/octet-stream"),
                ],
                "state": {"db": db},
            },
            receive,
        )
        with pytest.raises(HTTPException) as error:
            await web.import_bookmarks(request, "101")
        assert error.value.status_code == 422
        db.import_bookmarks.assert_not_awaited()

    def test_bookmark_upload_at_byte_limit(self):
        self.db.import_bookmarks = AsyncMock(return_value=(0, 0))
        data = b"<!DOCTYPE NETSCAPE-Bookmark-file-1><dl></dl>"
        with TestClient(web.app) as client:
            response = client.post(
                "/api/bookmarks",
                auth=self.auth,
                headers={
                    "Content-Type": "application/octet-stream",
                    "X-PKA-Upload": "1",
                },
                content=data.ljust(8 * 1024**2, b" "),
            )
        assert response.json() == {"added": 0, "already_saved": 0, "skipped": 0}

    def test_date_range_survives_embedding_downtime(self):
        self.embedder = SimpleNamespace(
            embed=AsyncMock(side_effect=web.EmbeddingError("unavailable"))
        )
        with TestClient(web.app) as client:
            failure = client.get(
                "/",
                auth=self.auth,
                params={
                    "q": "garden",
                    "mode": "semantic",
                    "tag": "Fruit & veg",
                    "from": "2026-12-15",
                    "tz": "Europe/Moscow",
                },
            )
            assert failure.status_code == 503
            link = re.search(r'href="([^"]+)">Try keyword search', failure.text).group(
                1
            )
            assert client.get(unescape(link), auth=self.auth).status_code == 200
        assert self.db.list_notes.await_args.kwargs == {
            "limit": 51,
            "offset": 0,
            "tag": "Fruit & veg",
            "saved_from": datetime(2026, 12, 14, 21, tzinfo=UTC),
        }

    def test_bookmark_upload_rejects_bad_file_before_storage(self):
        self.db.import_bookmarks = AsyncMock()
        headers = {"X-PKA-Upload": "1", "Content-Type": "application/octet-stream"}
        with TestClient(web.app) as client:
            assert (
                client.post("/api/bookmarks", headers=headers, content=b"").status_code
                == 401
            )
            assert (
                client.post("/api/bookmarks", auth=self.auth, content=b"").status_code
                == 403
            )
            assert (
                client.post(
                    "/api/bookmarks", headers=headers, auth=self.auth, content=b"<dl>"
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/bookmarks",
                    headers=headers,
                    auth=self.auth,
                    content=b"x" * (8 * 1024**2 + 1),
                ).status_code
                == 413
            )
        self.db.import_bookmarks.assert_not_awaited()

    def test_access_requires_configured_credentials(self):
        with TestClient(web.app) as client:
            assert client.get("/").status_code == 401
            assert client.get("/", auth=("101", "wrong")).status_code == 401
            with patch.dict("os.environ", {"PKA_WEB_USERS": "null"}):
                assert client.get("/", auth=self.auth).status_code == 401
        self.db.list_notes.assert_not_awaited()

    def test_search_and_detail_are_owner_scoped_and_escape_content(self):
        payload = "<script>alert(1)</script>"
        note = Note(
            id=23,
            kind="text",
            value=payload,
            status="ready",
            text=payload,
            summary=payload,
            tags=[payload],
            error=None,
        )
        self.db.list_notes.return_value = [note]
        self.db.get_note.side_effect = lambda owner_id, note_id: (
            note if (owner_id, note_id) == ("101", 23) else None
        )

        with TestClient(web.app) as client:
            response = client.get("/", params={"q": payload}, auth=self.auth)
            self.db.list_notes.assert_awaited_once_with(
                "101", payload, limit=51, offset=0
            )
            assert response.status_code == 200
            assert payload not in response.text
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in response.text
            assert 'name="mode"' not in response.text

            response = client.get("/notes/23", auth=self.auth)
            assert response.status_code == 200
            assert payload not in response.text
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in response.text
            assert client.get("/notes/23", auth=("202", "second")).status_code == 404

    def test_manage_routes_require_owner_json_and_delete_confirmation(self):
        self.db.edit_note = AsyncMock(return_value=True)
        self.db.change_tag = AsyncMock(return_value=True)
        self.db.delete_note = AsyncMock(return_value=True)
        path = "/api/notes/23"
        with TestClient(web.app) as client:
            for method, suffix, payload, mutation in [
                ("PATCH", "", {"value": "changed"}, self.db.edit_note),
                (
                    "POST",
                    "/tags",
                    {"action": "add", "tag": "Later"},
                    self.db.change_tag,
                ),
                ("DELETE", "", {"confirmed": True}, self.db.delete_note),
            ]:
                assert (
                    client.request(method, path + suffix, json=payload).status_code
                    == 401
                )
                assert client.request(
                    method,
                    path + suffix,
                    auth=self.auth,
                    headers={"Content-Type": "text/plain"},
                    content="{}",
                ).status_code in {415, 422}
                mutation.assert_not_awaited()
                assert (
                    client.request(
                        method, path + suffix, auth=self.auth, json=payload
                    ).status_code
                    == 204
                )
                assert mutation.await_args.args[:2] == ("101", 23)
                mutation.return_value = False
                assert (
                    client.request(
                        method, path + suffix, auth=("202", "second"), json=payload
                    ).status_code
                    == 404
                )

            self.db.delete_note.reset_mock()
            for payload in [
                {},
                {"confirmed": False},
                {"confirmed": "true"},
                {"confirmed": 1},
            ]:
                assert (
                    client.request(
                        "DELETE", path, auth=self.auth, json=payload
                    ).status_code
                    == 422
                )
            self.db.delete_note.assert_not_awaited()

    def test_manage_controls_preserve_mount_path_and_escape_values(self):
        self.db.get_note.return_value = Note(
            23,
            "image",
            "</textarea>",
            "queued",
            None,
            None,
            [],
            None,
            custom_tags=['"early" <draft>'],
        )
        with TestClient(web.app, root_path="/journal") as client:
            detail = client.get("/journal/notes/23", auth=self.auth).text
        assert 'action="/journal/api/notes/23"' in detail
        assert 'action="/journal/api/notes/23/tags"' in detail
        assert 'data-home="/journal/"' in detail
        assert "&lt;/textarea&gt;" in detail
        assert "&quot;early&quot; &lt;draft&gt;" in detail

    def test_only_json_creates_notes_for_authenticated_owner(self):
        with TestClient(web.app) as client:
            response = client.post(
                "/api/notes",
                auth=self.auth,
                content='{"value":"should not enqueue"}',
                headers={"Content-Type": "text/plain"},
            )
            assert response.status_code == 415
            self.db.enqueue.assert_not_awaited()

            response = client.post(
                "/api/notes", auth=self.auth, json={"value": "Заметка"}
            )
            assert response.status_code == 201
            assert response.json() == {"id": 23}
            assert self.db.enqueue.await_args.args[0] == "101"
            assert self.db.enqueue.await_args.args[1].value == "Заметка"

    def test_invalid_unicode_is_rejected_before_database_access(self):
        with TestClient(web.app) as client:
            response = client.post(
                "/api/notes",
                auth=self.auth,
                content=r'{"value":"\ud800"}',
                headers={"Content-Type": "application/json"},
            )
            assert response.status_code == 422
            assert client.get("/?q=%00", auth=self.auth).status_code == 422
        self.db.enqueue.assert_not_awaited()
        self.db.list_notes.assert_not_awaited()

    def test_photo_upload_validates_bytes_and_uses_authenticated_owner(self):
        self.embedder = SimpleNamespace(supports_images=True)
        output = BytesIO()
        Image.new("RGB", (16, 16), "red").save(output, "PNG")
        photo = output.getvalue()

        with TestClient(web.app) as client:
            assert 'name="photo"' in client.get("/", auth=self.auth).text
            files = {"photo": ("note.png", photo, "application/octet-stream")}
            assert client.post("/api/photos", files=files).status_code == 401
            response = client.post(
                "/api/photos",
                auth=self.auth,
                files=files,
                data={"caption": "  Red  "},
                headers={"X-PKA-Upload": "1"},
            )
            assert response.status_code == 201
            assert response.json() == {"id": 23}
            owner, note = self.db.enqueue.await_args.args
            assert owner == "101"
            assert (note.kind, note.value, note.image, note.image_media_type) == (
                "image",
                "Red",
                photo,
                "image/png",
            )
            response = client.post(
                "/api/photos",
                auth=self.auth,
                files={"photo": ("fake.png", b"invalid", "image/png")},
                headers={"X-PKA-Upload": "1"},
            )
            assert response.status_code == 422
            self.db.enqueue.assert_awaited_once()

    def test_audio_upload_requires_configuration_and_bounded_authenticated_file(
        self, monkeypatch
    ):
        monkeypatch.delenv("WHISPER_MODEL_PATH", raising=False)
        monkeypatch.setattr(web, "MAX_AUDIO_BYTES", 12)
        files = {"audio": ("note.ogg", b"OggSvoice", "audio/ogg")}
        headers = {"X-PKA-Upload": "1"}
        with TestClient(web.app) as client:
            assert 'name="audio"' not in client.get("/", auth=self.auth).text
            assert (
                client.post(
                    "/api/audio", files=files, headers=headers, auth=self.auth
                ).status_code
                == 503
            )
            monkeypatch.setenv("WHISPER_MODEL_PATH", "/models/test.bin")
            assert 'name="audio"' in client.get("/", auth=self.auth).text
            assert (
                client.post("/api/audio", files=files, headers=headers).status_code
                == 401
            )
            assert (
                client.post("/api/audio", files=files, auth=self.auth).status_code
                == 403
            )
            for data, status in [(b"fake", 422), (b"OggS" + bytes(10), 413)]:
                response = client.post(
                    "/api/audio",
                    auth=self.auth,
                    headers=headers,
                    files={"audio": ("note.ogg", data, "audio/ogg")},
                )
                assert response.status_code == status
        self.db.enqueue.assert_not_awaited()

    def test_incomplete_photo_upload_does_not_drop_the_caption(self):
        self.embedder = SimpleNamespace(supports_images=True)
        output = BytesIO()
        Image.new("RGB", (16, 16)).save(output, "PNG")
        with TestClient(web.app) as client:
            request = client.build_request(
                "POST",
                "/api/photos",
                files=[
                    ("photo", ("note.png", output.getvalue(), "image/png")),
                    ("caption", (None, "Incomplete caption.")),
                ],
            )
            truncated = (
                request.read().split(b"Incomplete caption.", 1)[0] + b"Incomplete"
            )
            response = client.post(
                "/api/photos",
                auth=self.auth,
                content=truncated,
                headers={
                    "Content-Type": request.headers["content-type"],
                    "X-PKA-Upload": "1",
                },
            )
            assert response.status_code == 422
            self.db.enqueue.assert_not_awaited()

    def test_photo_response_uses_owner_and_disables_caching(self):
        self.db.get_photo.side_effect = lambda owner, note_id: (
            (b"photo", "image/jpeg") if (owner, note_id) == ("101", 23) else None
        )
        with TestClient(web.app) as client:
            response = client.get("/notes/23/photo", auth=self.auth)
            assert response.status_code == 200
            assert response.content == b"photo"
            assert response.headers["content-type"] == "image/jpeg"
            assert response.headers["cache-control"] == "no-store"
            assert (
                client.get("/notes/23/photo", auth=("202", "second")).status_code == 404
            )

    def test_notebook_defaults_to_meaning_without_running_a_search(self):
        self.embedder = SimpleNamespace(embed=AsyncMock())

        with TestClient(web.app) as client:
            response = client.get("/", auth=self.auth)

        assert response.status_code == 200
        assert '<option value="semantic" selected>Meaning</option>' in response.text
        assert '<option value="20" selected>20</option>' in response.text
        self.embedder.embed.assert_not_awaited()
        self.db.list_notes.assert_awaited_once_with("101", "", limit=51, offset=0)

    def test_existing_search_url_without_a_mode_uses_keyword(self):
        self.embedder = SimpleNamespace(embed=AsyncMock())

        with TestClient(web.app) as client:
            response = client.get("/", params={"q": "blue door"}, auth=self.auth)

        assert response.status_code == 200
        assert '<option value="keyword" selected>Keyword</option>' in response.text
        self.embedder.embed.assert_not_awaited()
        self.db.list_notes.assert_awaited_once_with(
            "101", "blue door", limit=51, offset=0
        )

    def test_meaning_search_marks_only_the_first_ranked_result(self):
        self.embedder = SimpleNamespace(embed=AsyncMock(return_value=object()))
        self.db.search_similar.return_value = [
            Note(23, "image", "Blue door", "ready", None, None, [], None, 0.2),
            Note(42, "text", "Door in the garden", "ready", None, None, [], None, 0.4),
        ]

        with TestClient(web.app) as client:
            response = client.get(
                "/", params={"q": "door", "mode": "semantic"}, auth=self.auth
            )

        assert response.status_code == 200
        assert response.text.count("Top match") == 1
        assert (
            response.text.index("Top match")
            < response.text.index('href="/notes/23"')
            < response.text.index('href="/notes/42"')
        )

    def test_semantic_search_embeds_query_and_scopes_owner(self):
        embedding = object()
        self.embedder = SimpleNamespace(embed=AsyncMock(return_value=embedding))
        tag = 'work & "private"'

        with TestClient(web.app) as client:
            response = client.get(
                "/",
                params={"q": " сетевой экран ", "mode": "semantic", "tag": tag},
                auth=self.auth,
            )
            assert response.status_code == 200
            assert '<option value="semantic" selected>' in response.text
            assert 'name="tag" value="work &amp; &quot;private&quot;"' in response.text

        self.embedder.embed.assert_awaited_once_with("сетевой экран")
        self.db.search_similar.assert_awaited_once_with(
            "101", embedding, limit=20, tag=tag
        )
        self.db.list_notes.assert_not_awaited()

    def test_semantic_search_reranks_a_larger_pool_and_cites_owner_notes(self):
        embedding = object()
        self.embedder = SimpleNamespace(embed=AsyncMock(return_value=embedding))
        self.search_client = SimpleNamespace(
            search=AsyncMock(
                return_value=SearchResult(
                    ranked_ids=[42, 23],
                    answer="The door was <blue>.",
                    citations=[42, 23],
                )
            )
        )
        link = Note(
            id=23,
            kind="url",
            value="https://example.com/article",
            status="ready",
            text="The door was photographed in April. " * 100,
            summary="Background. " * 60,
            tags=[],
            error=None,
            cosine_distance=0.1,
        )
        note = Note(42, "text", "The <blue> door", "ready", None, None, [], None, 0.3)
        self.db.search_similar.return_value = [link, note]
        self.db.get_note.side_effect = lambda owner_id, note_id: (
            note if (owner_id, note_id) == ("101", 42) else None
        )
        parent = FastAPI(lifespan=web.lifespan)
        parent.mount("/team#1/pka", web.app)

        with TestClient(parent) as client:
            response = client.get(
                "/team%231/pka/",
                params={"q": " What color was the door? ", "mode": "semantic", "k": 1},
                auth=self.auth,
            )
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert "Answer from your notes" in response.text
            assert "The door was &lt;blue&gt;." in response.text
            assert "The door was <blue>." not in response.text
            assert "The &lt;blue&gt; door" in response.text
            assert "The <blue> door" not in response.text
            answer, results = response.text.split("<h3>Search results</h3>")
            assert 'href="/team%231/pka/notes/42"' in answer
            assert 'href="/team%231/pka/notes/23"' in answer
            assert 'href="/team%231/pka/notes/42"' in results
            assert 'href="/team%231/pka/notes/23"' not in results
            assert "Vector similarity 0.70" in results
            assert "LLM reranks" in results

            source_url = "/team%231/pka/notes/42"
            assert client.get(source_url, auth=self.auth).status_code == 200
            assert client.get(source_url, auth=("202", "second")).status_code == 404

        self.db.search_similar.assert_awaited_once_with(
            "101", embedding, limit=MAX_SEARCH_CANDIDATES
        )
        self.search_client.search.assert_awaited_once()
        request = self.search_client.search.await_args.args[0]
        assert request.query == "What color was the door?"
        assert [candidate.id for candidate in request.candidates] == [23, 42]
        assert len(request.candidates[0].text) == MAX_SOURCE_CHARS
        assert link.value not in request.candidates[0].text
        assert "The door was photographed in April." in request.candidates[0].text
        assert request.candidates[1].text == note.value

    def test_reranking_preserves_image_position_and_can_abstain(self):
        self.embedder = SimpleNamespace(embed=AsyncMock(), supports_images=True)
        self.search_client = SimpleNamespace(
            search=AsyncMock(
                return_value=SearchResult(
                    ranked_ids=[31, 23], answer=None, citations=[]
                )
            )
        )
        self.db.search_similar.return_value = [
            Note(23, "text", "First", "ready", None, None, [], None, 0.1),
            Note(42, "image", "", "ready", None, None, [], None, 0.2),
            Note(31, "text", "Third", "ready", None, None, [], None, 0.3),
        ]

        with TestClient(web.app) as client:
            response = client.get(
                "/",
                params={"q": "When did I save the photo?", "mode": "semantic"},
                auth=self.auth,
            )

        assert response.status_code == 200
        assert "did not provide enough evidence" in response.text
        assert "<h4>Sources</h4>" not in response.text
        assert re.findall(r'href="/notes/(\d+)"', response.text) == ["31", "42", "23"]
        request = self.search_client.search.await_args.args[0]
        assert [candidate.id for candidate in request.candidates] == [23, 31]

    @pytest.mark.parametrize("slow_rank", [False, True])
    def test_search_endpoint_preserves_safe_order_on_stage_failure(
        self, monkeypatch, slow_rank
    ):
        self.embedder = SimpleNamespace(embed=AsyncMock(), supports_images=True)
        notes = [
            Note(23, "text", "First", "ready", None, None, [], None, 0.1),
            Note(42, "image", "", "ready", None, None, [], None, 0.2),
            Note(31, "text", "Second", "ready", None, None, [], None, 0.3),
            Note(79, "text", "Third", "ready", None, None, [], None, 0.4),
        ]
        foreign = Note(99, "text", "Private", "ready", None, None, [], None, 0.0)
        self.db.search_similar.side_effect = lambda owner, *args, **kw: (
            notes if owner == "101" else [foreign]
        )
        prompts = []

        def model(result):
            def complete(tokens, grammar, *, stop_event):
                prompts.append(json.loads(bytes(tokens))["notes"])
                if slow_rank:
                    assert stop_event.wait(1)
                return {
                    "choices": [{"text": json.dumps(result), "finish_reason": "stop"}]
                }

            return SimpleNamespace(
                config=ModelConfig(),
                chat_tokens=lambda system, content: list(content.encode()),
                complete=complete,
            )

        inference = LocalInference(
            model({"answer": "Invalid source", "citations": [99]}),
            reranker=model({"ranked_ids": [3, 1, 2]}),
        )
        service = create_search_app(None)
        monkeypatch.setattr("app.processing.search._search_grammar", lambda *args: None)
        monkeypatch.setattr(web, "SEARCH_TIMEOUT_SECONDS", 0.5)

        async def endpoint(scope, receive, send):
            scope["state"] = {"inference": inference}
            await service(scope, receive, send)

        @asynccontextmanager
        async def open_client():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=endpoint)
            ) as client:
                yield SearchClient(client, httpx.URL("http://worker/search"))

        monkeypatch.setattr(web, "open_search_client", open_client)
        with TestClient(web.app) as client:
            response = client.get("/?q=query&mode=semantic&k=2", auth=self.auth)
        assert response.status_code == 200
        assert re.findall(r'href="/notes/(\d+)"', response.text) == [
            "23" if slow_rank else "79",
            "42",
        ]
        assert "Invalid source" not in response.text
        assert "Private" not in response.text
        contents = [[row["text"] for row in prompt] for prompt in prompts]
        assert contents[0] == ["First", "Second", "Third"]
        if not slow_rank:
            assert contents[1] == ["Third", "First", "Second"]

    def test_semantic_deadline_includes_embedding(self, monkeypatch):
        async def stalled(query):
            await asyncio.Event().wait()

        monkeypatch.setattr(web, "SEARCH_TIMEOUT_SECONDS", 0.02)
        self.embedder = SimpleNamespace(embed=stalled)
        with TestClient(web.app) as client:
            response = client.get("/?q=query&mode=semantic", auth=self.auth)
        assert "Semantic search is unavailable." in response.text
        self.db.search_similar.assert_not_awaited()

    def test_deadline_does_not_wait_for_canceled_database_cleanup(self, monkeypatch):
        from threading import Event

        release, finished = Event(), Event()

        async def stalled(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.to_thread(release.wait, 2)
                finished.set()

        monkeypatch.setattr(web, "SEARCH_TIMEOUT_SECONDS", 0.05)
        self.embedder = SimpleNamespace(embed=AsyncMock())
        self.db.search_similar.side_effect = stalled
        with TestClient(web.app) as client:
            try:
                response = client.get("/?q=query&mode=semantic", auth=self.auth)
                assert "Semantic search is unavailable." in response.text
                assert not finished.is_set()
            finally:
                release.set()
        assert finished.is_set()

    def test_unavailable_llm_search_preserves_vector_results(self):
        self.embedder = SimpleNamespace(embed=AsyncMock())
        self.search_client = SimpleNamespace(
            search=AsyncMock(side_effect=SearchUnavailable("private detail"))
        )
        self.db.search_similar.return_value = [
            Note(23, "text", "First", "ready", None, None, [], None, 0.1),
            Note(42, "text", "Second", "ready", None, None, [], None, 0.2),
        ]

        with TestClient(web.app) as client:
            response = client.get(
                "/",
                params={"q": "first", "mode": "semantic", "k": 1},
                auth=self.auth,
            )

        assert response.status_code == 200
        assert "LLM search is unavailable. Showing vector matches." in response.text
        assert "private detail" not in response.text
        assert re.findall(r'href="/notes/(\d+)"', response.text) == ["23"]

    def test_image_only_search_does_not_call_the_text_model(self):
        self.embedder = SimpleNamespace(embed=AsyncMock(), supports_images=True)
        self.search_client = SimpleNamespace(search=AsyncMock())
        self.db.search_similar.return_value = [
            Note(42, "image", "", "ready", None, None, [], None, 0.1),
        ]

        with TestClient(web.app) as client:
            response = client.get(
                "/", params={"q": "red circle", "mode": "semantic"}, auth=self.auth
            )

        assert response.status_code == 200
        assert 'href="/notes/42"' in response.text
        assert "Matching notes have no text to answer from." in response.text
        self.search_client.search.assert_not_awaited()

    @pytest.mark.parametrize(
        ("mount_path", "url_path"),
        (
            ("/pka", "/pka"),
            ("/team#1/pka", "/team%231/pka"),
            ("/team?2/pka", "/team%3F2/pka"),
        ),
    )
    def test_search_and_note_navigation_use_the_mount_path(self, mount_path, url_path):
        note = Note(
            id=23,
            kind="image",
            value="Reference photo",
            text=None,
            status="queued",
            summary=None,
            tags=[],
            error=None,
            cosine_distance=0.186,
        )
        self.embedder = SimpleNamespace(
            embed=AsyncMock(return_value=object()), supports_images=True
        )
        self.db.search_similar.return_value = [note]
        self.db.get_note.return_value = note
        self.db.get_photo.return_value = (b"photo", "image/jpeg")
        parent = FastAPI(lifespan=web.lifespan)
        parent.mount(mount_path, web.app)
        with TestClient(parent) as client:
            results = client.get(
                f"{url_path}/",
                params={"q": "photo", "mode": "semantic"},
                auth=self.auth,
            )
            assert results.status_code == 200
            assert f'href="{url_path}/notes/23"' in results.text
            assert "Similarity 0.81" in results.text
            assert f'action="{url_path}/#find" method="get"' in results.text
            assert f'action="{url_path}/api/notes"' in results.text
            assert f'action="{url_path}/api/photos"' in results.text
            assert f'data-note-path="{url_path}/notes/"' in results.text

            detail = client.get(f"{url_path}/notes/23", auth=self.auth)
            assert detail.status_code == 200
            assert f'href="{url_path}/">All notes' in detail.text
            assert f'href="{url_path}/notes/23">Refresh status' in detail.text
            assert f'src="{url_path}/notes/23/photo"' in detail.text
            assert (
                client.get(f"{url_path}/notes/23/photo", auth=self.auth).content
                == b"photo"
            )

    @pytest.mark.parametrize("limit", (1, 12, 50))
    def test_semantic_search_honors_and_preserves_result_limit(self, limit):
        embedding = object()
        self.embedder = SimpleNamespace(embed=AsyncMock(return_value=embedding))
        with TestClient(web.app) as client:
            response = client.get(
                "/",
                params={"q": "network", "mode": "semantic", "k": limit},
                auth=self.auth,
            )
        assert response.status_code == 200
        choices = re.search(
            r'<select id="k" name="k">(.*?)</select>', response.text, re.S
        )
        assert choices is not None
        assert re.findall(r'<option value="([^"]+)"', choices[1]) == [
            str(value) for value in range(1, 51)
        ]
        assert f'<option value="{limit}" selected>' in choices[1]
        self.db.search_similar.assert_awaited_once_with("101", embedding, limit=limit)

    @pytest.mark.parametrize("limit", ("0", "51", "1.5", "many"))
    def test_invalid_result_limit_is_rejected_before_embedding(self, limit):
        self.embedder = SimpleNamespace(embed=AsyncMock())
        with TestClient(web.app) as client:
            response = client.get(
                "/",
                params={"q": "network", "mode": "semantic", "k": limit},
                auth=self.auth,
            )
        assert response.status_code == 422
        self.embedder.embed.assert_not_awaited()
        self.db.search_similar.assert_not_awaited()

    @pytest.mark.parametrize("limit", ("", "51", "1e1"))
    def test_keyword_search_ignores_an_invalid_semantic_result_limit(self, limit):
        self.embedder = SimpleNamespace(embed=AsyncMock())
        self.search_client = SimpleNamespace(search=AsyncMock())
        with TestClient(web.app) as client:
            response = client.get(
                "/",
                params={"q": "network", "mode": "keyword", "k": limit},
                auth=self.auth,
            )
        assert response.status_code == 200
        self.embedder.embed.assert_not_awaited()
        self.search_client.search.assert_not_awaited()
        self.db.list_notes.assert_awaited_once_with(
            "101", "network", limit=51, offset=0
        )

    @pytest.mark.parametrize("configured", (True, False))
    def test_unavailable_semantic_search_links_to_keyword_results(self, configured):
        if configured:
            self.embedder = SimpleNamespace(
                embed=AsyncMock(
                    side_effect=web.EmbeddingError("internal provider error")
                )
            )

        query = "экран & сеть"
        parent = FastAPI(lifespan=web.lifespan)
        parent.mount("/team#1/pka", web.app)
        with TestClient(parent) as client:
            response = client.get(
                "/team%231/pka/",
                params={"q": query, "mode": "semantic"},
                auth=self.auth,
            )
            assert response.status_code == 503
            assert response.headers["content-type"].startswith("text/html")
            assert "internal provider error" not in response.text
            match = re.search(r'href="([^"]+)">Try keyword search</a>', response.text)
            assert match is not None
            response = client.get(unescape(match[1]), auth=self.auth)
            assert response.status_code == 200

        self.db.search_similar.assert_not_awaited()
        self.db.list_notes.assert_awaited_once_with("101", query, limit=51, offset=0)


def test_semantic_citation_preserves_displayed_title_and_zone():
    from zoneinfo import ZoneInfo

    from app.intake.web_views import SearchExplanation, render_home

    note = Note(
        12,
        "url",
        "https://a.test",
        "ready",
        "Text",
        "Summary",
        [],
        None,
        page_title="Research & <draft>",
    )
    page = render_home(
        [note],
        "research",
        root_path="",
        result_limit=1,
        semantic_available=True,
        semantic_selected=True,
        zone=ZoneInfo("Europe/Moscow"),
        explanation=SearchExplanation("Answer", (note,)),
    )
    assert (
        b'<a href="/notes/12?tz=Europe%2FMoscow">Research &amp; &lt;draft&gt;</a>'
        in page.body
    )
