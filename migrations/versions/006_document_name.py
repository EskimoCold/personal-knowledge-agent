"""Retain the filename of imported text notes."""

from alembic import op

revision = "006_document_name"
down_revision = "005_custom_tags"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "ALTER TABLE notes ADD COLUMN document_name text "
        "CHECK (document_name IS NULL OR kind = 'text')"
    )


def downgrade() -> None:
    op.drop_column("notes", "document_name")
