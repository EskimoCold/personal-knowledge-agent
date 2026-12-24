import pytest

from app.intake.bookmarks import parse_bookmarks


def export(entries: str) -> bytes:
    return f"<!DOCTYPE NETSCAPE-Bookmark-file-1>\n<DL><p>{entries}</DL><p>".encode()


def test_parse_nested_export():
    entries, skipped = parse_bookmarks(
        export(
            '<DT><H3>News</H3><DL><p><DT><A HREF="https://a.test/p">A &amp; B</A>'
            '<DT><A href="https://a.test/p"> </A><DT><A href="file:///old">Old</A>'
            '<DT><A HREF="bad">Bad</A></DL>'
        )
    )
    assert [(n.value, title) for n, title in entries] == [
        ("https://a.test/p", "A & B"),
        ("https://a.test/p", None),
    ]
    assert skipped == 2
    assert parse_bookmarks(export("")) == ([], 0)


@pytest.mark.parametrize(
    "data",
    [
        b"<html><a href='https://a.test'>A</a></html>",
        b"<!DOCTYPE NETSCAPE-Bookmark-file-1><dl><dl></dl>",
        b"",
        export("").replace(b"<DL>", b""),
    ],
)
def test_reject_incomplete_or_unrecognized_file(data):
    with pytest.raises(ValueError):
        parse_bookmarks(data)


def test_entry_limit_counts_skipped_and_repeats():
    entry = '<dt><a href="file:///old">Old</a>'
    assert parse_bookmarks(export(entry * 1000)) == ([], 1000)
    with pytest.raises(ValueError):
        parse_bookmarks(export(entry * 1001))


def test_bookmark_href_must_be_a_standalone_url():
    assert parse_bookmarks(export('<a href="read https://a.test">Bad</a>')) == ([], 1)


@pytest.mark.parametrize("port", ["xyz", "70000", "0"])
def test_invalid_port_is_skipped(port):
    assert parse_bookmarks(export(f'<DT><A HREF="https://a.test:{port}/">Old</A>')) == (
        [],
        1,
    )
