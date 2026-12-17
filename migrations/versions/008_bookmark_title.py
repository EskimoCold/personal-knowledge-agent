"""Preserve imported bookmark names separately from fetched webpage titles."""

from alembic import op

revision = "008_bookmark_title"
down_revision = "007_merge_audio_documents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE notes ADD COLUMN bookmark_title text "
        "CHECK (bookmark_title IS NULL OR kind = 'url')"
    )
    # Before extraction the only possible title came from the bookmark file.
    op.execute(
        "UPDATE notes SET bookmark_title = page_title, page_title = NULL "
        "WHERE kind = 'url' AND text IS NULL AND page_title IS NOT NULL"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE notes SET page_title = bookmark_title "
        "WHERE bookmark_title IS NOT NULL AND page_title IS NULL"
    )
    op.drop_column("notes", "bookmark_title")
