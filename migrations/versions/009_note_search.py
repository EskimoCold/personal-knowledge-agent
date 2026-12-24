"""Index keywords and tags, and store source passage vectors."""

from alembic import op

revision = "009_note_search"
down_revision = "008_bookmark_title"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public")
    op.execute("""
        CREATE TABLE note_passages (
            note_id bigint REFERENCES notes ON DELETE CASCADE,
            start_pos integer CHECK (start_pos >= 0),
            embedding public.vector NOT NULL,
            PRIMARY KEY (note_id, start_pos)
        )
    """)
    op.execute("""
        ALTER TABLE notes ADD COLUMN search_vector tsvector,
            ADD COLUMN search_text text, ADD COLUMN search_tags text[]
    """)
    op.execute("""
        CREATE FUNCTION index_note() RETURNS trigger LANGUAGE plpgsql AS $$
        DECLARE
            headings text;
            body text;
        BEGIN
            NEW.search_tags := ARRAY(
                SELECT lower(tag) FROM unnest(NEW.tags || NEW.custom_tags) AS tag
            );
            headings := array_to_string(NEW.search_tags, ' ');
            IF NEW.status = 'ready' OR NEW.kind = 'url' OR
               NEW.document_name IS NOT NULL OR NEW.text IS NOT NULL THEN
                headings := concat_ws(' ', headings, NEW.page_title, NEW.bookmark_title, NEW.document_name);
                body := concat_ws(' ', NEW.value, nullif(NEW.text, NEW.value));
            END IF;
            NEW.search_text := lower(concat_ws(' ', headings, NEW.summary, body));
            BEGIN
                NEW.search_vector :=
                    setweight(to_tsvector('simple', headings), 'A') ||
                    setweight(to_tsvector('simple', coalesce(NEW.summary, '')), 'B') ||
                    to_tsvector('simple', coalesce(body, ''));
            EXCEPTION WHEN program_limit_exceeded THEN
                -- A large article can exceed the tsvector size limit. Keep literal search.
                NEW.search_vector := ''::tsvector;
            END;
            RETURN NEW;
        END
        $$
    """)
    op.execute("""
        CREATE TRIGGER notes_index_search BEFORE INSERT OR UPDATE OF
            kind, status, value, text, summary, tags, custom_tags, page_title,
            bookmark_title, document_name ON notes
        FOR EACH ROW EXECUTE FUNCTION index_note()
    """)
    op.execute("UPDATE notes SET value = value")
    op.execute("CREATE INDEX notes_keywords ON notes USING gin (search_vector)")
    op.execute("CREATE INDEX notes_tags ON notes USING gin (search_tags)")
    op.execute(
        "CREATE INDEX notes_literal ON notes USING gin (search_text public.gin_trgm_ops)"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER notes_index_search ON notes")
    op.execute("DROP FUNCTION index_note()")
    op.execute("""
        ALTER TABLE notes DROP COLUMN search_vector,
            DROP COLUMN search_text, DROP COLUMN search_tags
    """)
    op.drop_table("note_passages")
