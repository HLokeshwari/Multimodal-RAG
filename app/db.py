import os
import psycopg
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from dotenv import load_dotenv

load_dotenv()

# ── Model configs ─────────────────────────────────────────────────────────────
# Each entry: (table_name, embed_dim)
_PGVECTOR_HNSW_MAX_DIM = int(os.getenv("PGVECTOR_HNSW_MAX_DIM", "2000"))

MODEL_CONFIGS = {
    "azure": {
        "table":     "pacca_doc_store_azure",
        "embed_dim": 3072,
        "use_hnsw":  3072 <= _PGVECTOR_HNSW_MAX_DIM,
    },
    "jina": {
        "table":     "pacca_doc_store_jina",
        "embed_dim": 1024,
        "use_hnsw":  1024 <= _PGVECTOR_HNSW_MAX_DIM,
    },
    "clip": {
        "table":     "pacca_doc_store_clip",
        "embed_dim": 512,
        "use_hnsw":  512 <= _PGVECTOR_HNSW_MAX_DIM,
    },
}

VALID_MODELS = list(MODEL_CONFIGS.keys())


def get_table(model: str) -> str:
    cfg = MODEL_CONFIGS.get(model)
    if not cfg:
        raise ValueError(f"Unknown model '{model}'. Valid: {VALID_MODELS}")
    return cfg["table"]


# ── Connection pool ───────────────────────────────────────────────────────────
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


# ── Schema helpers ────────────────────────────────────────────────────────────

def _create_table_for_model(cur, model: str):
    """Create the table + indexes for one model (idempotent)."""
    cfg = MODEL_CONFIGS[model]
    table     = cfg["table"]
    embed_dim = cfg["embed_dim"]
    use_hnsw  = cfg["use_hnsw"]

    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {table} (
            id          BIGSERIAL PRIMARY KEY,
            doc_name    TEXT NOT NULL,
            chunk_index INT  NOT NULL,
            chunk       TEXT NOT NULL,
            embedding   vector({embed_dim}),
            metadata    JSONB DEFAULT '{{}}'::jsonb,
            tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', chunk)) STORED,
            created_at  TIMESTAMPTZ DEFAULT NOW(),
            namespace   TEXT NOT NULL DEFAULT 'default'
        );
    """)
    # Migration: safe no-op if column already exists; assigns 'default' to old rows.
    cur.execute(f"""
        ALTER TABLE {table}
        ADD COLUMN IF NOT EXISTS namespace TEXT NOT NULL DEFAULT 'default';
    """)
    cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_tsv_idx ON {table} USING GIN (tsv);")
    cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_doc_idx ON {table} (doc_name);")
    cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_ns_idx  ON {table} (namespace);")
    if use_hnsw:
        cur.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_emb_idx "
            f"ON {table} USING hnsw (embedding vector_cosine_ops);"
        )
    else:
        cur.execute(f"DROP INDEX IF EXISTS {table}_emb_idx;")

    # ── Optional pg_trgm trigram index for technical identifier matching ───
    # Enabled via ENABLE_TRIGRAM_SEARCH=true.  Falls back gracefully if
    # the pg_trgm extension is unavailable on the PostgreSQL server.
    if os.getenv("ENABLE_TRIGRAM_SEARCH", "").lower() in ("1", "true", "yes"):
        try:
            cur.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {table}_trgm_idx "
                f"ON {table} USING GIN (chunk gin_trgm_ops);"
            )
        except Exception as exc:
            import logging
            logging.getLogger("uvicorn.error").warning(
                "db: pg_trgm index creation failed for %s — trigram search disabled: %s",
                table, exc,
            )


def init_schema(model: str = "all"):
    """Create tables for one model or all models (idempotent)."""
    targets = VALID_MODELS if model == "all" else [model]
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            for m in targets:
                _create_table_for_model(cur, m)
    finally:
        release_conn(conn)


def reset_schema(model: str = "all"):
    """Drop and recreate tables for one model or all models."""
    targets = VALID_MODELS if model == "all" else [model]
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            for m in targets:
                table = MODEL_CONFIGS[m]["table"]
                cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE;")
        with conn.cursor() as cur:
            for m in targets:
                _create_table_for_model(cur, m)
    finally:
        release_conn(conn)


def list_namespaces(model: str) -> list[str]:
    """Return sorted distinct namespace values for the given model's table."""
    table = get_table(model)
    conn  = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT DISTINCT namespace FROM {table} ORDER BY namespace;")
            return [r[0] for r in cur.fetchall()]
    finally:
        release_conn(conn)


if __name__ == "__main__":
    try:
        init_schema("all")
        print("Schema initialized for all models:")
        for m, cfg in MODEL_CONFIGS.items():
            print(f"  {m:6s} → {cfg['table']} (vector dim={cfg['embed_dim']})")
    finally:
        _POOL.close()
