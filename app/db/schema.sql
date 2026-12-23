CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (

    id BIGSERIAL PRIMARY KEY,

    source TEXT NOT NULL,

    page INTEGER NOT NULL CHECK (page > 0),

    chunk_id INTEGER NOT NULL CHECK (chunk_id >= 0),

    content TEXT NOT NULL,

    embedding VECTOR(384) NOT NULL,

    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (source, page, chunk_id)

);

CREATE INDEX IF NOT EXISTS idx_chunks_source
ON document_chunks (source);