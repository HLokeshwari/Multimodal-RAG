import os
import psycopg
from pgvector.psycopg import register_vector
from dotenv import load_dotenv

load_dotenv()

EMBED_DIM = int(os.getenv("EMBED_DIM", "4096"))


def get_conn():
    conn = psycopg.connect(
        host=os.getenv("PG_HOST"),
        port=os.getenv("PG_PORT"),
        dbname=os.getenv("PG_DB"),
        user=os.getenv("PG_USER"),
        password=os.getenv("PG_PASSWORD"),
        autocommit=True,
    )
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    register_vector(conn)
    return conn


def init_schema():
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                id          BIGSERIAL PRIMARY KEY,
                doc_name    TEXT NOT NULL,
                chunk_index INT  NOT NULL,
                chunk       TEXT NOT NULL,
                embedding   vector({EMBED_DIM}),
                metadata    JSONB DEFAULT '{{}}'::jsonb,
                tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', chunk)) STORED,
                created_at  TIMESTAMPTZ DEFAULT NOW()
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS rag_chunks_tsv_idx ON rag_chunks USING GIN (tsv);")
        cur.execute("CREATE INDEX IF NOT EXISTS rag_chunks_doc_idx ON rag_chunks (doc_name);")
        # HNSW index for cosine similarity (lists/probes-free, good recall)
        cur.execute(
            "CREATE INDEX IF NOT EXISTS rag_chunks_emb_idx "
            "ON rag_chunks USING hnsw (embedding vector_cosine_ops);"
        )
    conn.close()


if __name__ == "__main__":
    init_schema()
    print("Schema initialized.")
