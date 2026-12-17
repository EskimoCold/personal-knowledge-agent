"""Record note save times and searchable webpage titles."""

from alembic import op

revision = "004_note_metadata"
down_revision = "003_note_images"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE notes ADD COLUMN page_title text, ADD COLUMN saved_at timestamptz"
    )
    # Earlier rows have no reliable save time.
    op.execute("ALTER TABLE notes ALTER COLUMN saved_at SET DEFAULT CURRENT_TIMESTAMP")
    op.execute(
        "CREATE INDEX notes_url_lookup ON notes (owner_id, md5(value), id) WHERE kind = 'url'"
    )


def downgrade() -> None:
    op.execute("DROP INDEX notes_url_lookup")
    op.execute("ALTER TABLE notes DROP COLUMN saved_at, DROP COLUMN page_title")
