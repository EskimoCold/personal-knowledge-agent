"""Store bounded audio with each recording."""

from alembic import op

revision = "004_note_audio"
down_revision = "003_note_images"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE notes
            DROP CONSTRAINT notes_kind_check,
            ADD COLUMN audio_data bytea,
            ADD CONSTRAINT notes_kind_check CHECK (kind IN ('text', 'url', 'image', 'audio')),
            ADD CONSTRAINT notes_audio_check CHECK (
                (kind = 'audio') = (audio_data IS NOT NULL)
                AND octet_length(audio_data) BETWEEN 1 AND 20971520
            )
        """
    )


def downgrade() -> None:
    op.execute("LOCK TABLE notes IN ACCESS EXCLUSIVE MODE")
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM notes WHERE kind = 'audio') THEN
                RAISE EXCEPTION 'Downgrading would discard stored audio notes';
            END IF;
        END;
        $$
        """
    )
    op.execute(
        """
        ALTER TABLE notes
            DROP CONSTRAINT notes_kind_check,
            ADD CONSTRAINT notes_kind_check CHECK (kind IN ('text', 'url', 'image')),
            DROP CONSTRAINT notes_audio_check,
            DROP COLUMN audio_data
        """
    )
