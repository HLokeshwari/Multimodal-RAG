import os
import psycopg
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from dotenv import load_dotenv

load_dotenv()

EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))
# Azure Database for PostgreSQL + pgvector: HNSW indexes cap at this width.
_PGVECTOR_HNSW_MAX_DIM = int(os.getenv("PGVECTOR_HNSW_MAX_DIM", "2000"))
USE_HNSW_EMB_INDEX = EMBED_DIM <= _PGVECTOR_HNSW_MAX_DIM
_POOL_MIN = int(os.getenv("PG_POOL_MIN_SIZE", "1"))
_POOL_MAX = int(os.getenv("PG_POOL_MAX_SIZE", "10"))


def _conninfo() -> str:
    return (
        f"host={os.getenv('PG_HOST')} "
        f"port={os.getenv('PG_PORT')} "
        f"dbname={os.getenv('PG_DB')} "
        f"user={os.getenv('PG_USER')} "
        f"password={os.getenv('PG_PASSWORD')}"
    )


def _configure_conn(conn):
    # Register pgvector adapters once per physical connection.
    register_vector(conn)


_POOL = ConnectionPool(
    conninfo=_conninfo(),
    min_size=_POOL_MIN,
    max_size=_POOL_MAX,
    kwargs={"autocommit": True, "connect_timeout": int(os.getenv("PG_CONNECT_TIMEOUT", "10"))},
    configure=_configure_conn,
    check=ConnectionPool.check_connection,
    open=True,
 )


def get_conn():
    # Retry once in case the pool hands out a connection that just got dropped.
    last_exc = None
    for _ in range(2):
        try:
            conn = _POOL.getconn()
            if conn.closed:
                release_conn(conn)
                continue
            return conn
        except psycopg.OperationalError as e:
            last_exc = e
    if last_exc:
        raise last_exc
    raise psycopg.OperationalError("Unable to acquire a healthy DB connection from pool.")


def release_conn(conn):
    _POOL.putconn(conn)


def reset_schema():
    """Drop ``rag_chunks`` and all its indexes, then recreate from ``EMBED_DIM``."""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS rag_chunks CASCADE;")
    finally:
        release_conn(conn)
    init_schema()


def init_schema():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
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
            # On Azure pgvector, ANN indexes are limited to <= 2000 dimensions.
            # For wider vectors (e.g., 3072), fall back to exact vector scan.
            if USE_HNSW_EMB_INDEX:
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS rag_chunks_emb_idx "
                    "ON rag_chunks USING hnsw (embedding vector_cosine_ops);"
                )
            else:
                cur.execute("DROP INDEX IF EXISTS rag_chunks_emb_idx;")
    finally:
        release_conn(conn)


if __name__ == "__main__":
    init_schema()
    print("Schema initialized.")
