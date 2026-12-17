"""Keep owner-assigned tags independently from generated tags."""

from alembic import op

revision = "005_custom_tags"
down_revision = "004_note_metadata"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE notes ADD COLUMN custom_tags text[] NOT NULL DEFAULT '{}'")


def downgrade() -> None:
    op.execute("ALTER TABLE notes DROP COLUMN custom_tags")
