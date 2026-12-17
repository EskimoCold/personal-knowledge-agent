"""Join the independent audio and document migrations."""

revision = "007_merge_audio_documents"
down_revision = ("006_document_name", "004_note_audio")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
