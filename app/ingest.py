import json
import logging
import time
from typing import Dict, Any
from db import get_conn, get_table, init_schema, release_conn
from chunker import paragraph_chunks_with_meta
from embedder import embed_passages

logger = logging.getLogger("uvicorn.error")


def _check_hash_globally(conn, table: str, new_hash: str, doc_name: str, namespace: str) -> str | None:
    """
    Returns:
      "same_name"    → same filename, same content  → skip
      "renamed:<old>"→ different filename, same content → warn user
      None           → new or modified content → proceed
    """
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT doc_name FROM {table} WHERE metadata->>'file_hash' = %s AND namespace = %s LIMIT 1;",
            (new_hash, namespace),
        )
        row = cur.fetchone()
    if not row:
        return None
    existing_name = row[0]
    if existing_name == doc_name:
        return "same_name"
    return f"renamed:{existing_name}"


def ingest_file(
    file_path: str,
    doc_name: str,
    model: str = "azure",
    namespace: str = "default",
    extra_meta: Dict[str, Any] | None = None,
    progress_cb=None,
) -> int | str:
    started = time.perf_counter()
    table   = get_table(model)

    def _progress(stage: str, **data):
        if progress_cb:
            progress_cb(stage, **data)

    _progress("schema_init")
    init_schema(model)
    _progress("chunking")
    chunks, meta_list = paragraph_chunks_with_meta(file_path)
    _progress("chunking_done", chunks=len(chunks))
    if not chunks:
        logger.info(
            "ingest_file doc=%s model=%s stage=done chunks=0 elapsed_s=%.2f",
            doc_name, model, time.perf_counter() - started,
        )
        return 0

    _progress("dedupe_check")
    conn = get_conn()
    try:
        new_hash = meta_list[0]["file_hash"]
        status   = _check_hash_globally(conn, table, new_hash, doc_name, namespace)
    finally:
        release_conn(conn)

    if status == "same_name":
        logger.info(
            "ingest_file doc=%s model=%s stage=skip reason=same_name elapsed_s=%.2f",
            doc_name, model, time.perf_counter() - started,
        )
        return "skipped"
    if status and status.startswith("renamed:"):
        old_name = status.split(":", 1)[1]
        logger.info(
            "ingest_file doc=%s model=%s stage=skip reason=duplicate_of=%s elapsed_s=%.2f",
            doc_name, model, old_name, time.perf_counter() - started,
        )
        return f"duplicate:{old_name}"

    _progress("embedding", chunks=len(chunks))
    t_embed = time.perf_counter()
    embeddings = embed_passages(chunks, model=model)
    embed_elapsed = time.perf_counter() - t_embed
    _progress("embedding_done", chunks=len(chunks), embed_seconds=round(embed_elapsed, 2))

    _progress("db_write", rows=len(chunks))
    t_db = time.perf_counter()
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"DELETE FROM {table} WHERE doc_name = %s AND namespace = %s;", (doc_name, namespace))
            for chunk, emb, meta in zip(chunks, embeddings, meta_list):
                if extra_meta:
                    meta.update(extra_meta)
                meta["embed_model"] = model          # record which model was used
                cur.execute(
                    f"""INSERT INTO {table} (doc_name, chunk_index, chunk, embedding, metadata, namespace)
                       VALUES (%s, %s, %s, %s, %s::jsonb, %s)""",
                    (doc_name, meta["chunk_index"], chunk, emb, json.dumps(meta), namespace),
                )
    finally:
        release_conn(conn)
    db_elapsed    = time.perf_counter() - t_db
    total_elapsed = time.perf_counter() - started
    logger.info(
        "ingest_file doc=%s model=%s stage=done chunks=%d embed_s=%.2f db_s=%.2f total_s=%.2f",
        doc_name, model, len(chunks), embed_elapsed, db_elapsed, total_elapsed,
    )
    _progress(
        "done",
        chunks=len(chunks),
        embed_seconds=round(embed_elapsed, 2),
        db_seconds=round(db_elapsed, 2),
        total_seconds=round(total_elapsed, 2),
    )
    return len(chunks)
