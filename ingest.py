import json
from typing import Dict, Any
from db import get_conn, init_schema
from chunker import paragraph_chunks_with_meta
from embedder import embed_passages


def _check_hash_globally(conn, new_hash: str, doc_name: str) -> str | None:
    """
    Returns:
      "same_name"    → same filename, same content  → skip
      "renamed:<old>"→ different filename, same content → warn user
      None           → new or modified content → proceed
    """
    with conn.cursor() as cur:
        cur.execute(
            "SELECT doc_name FROM rag_chunks WHERE metadata->>'file_hash' = %s LIMIT 1;",
            (new_hash,),
        )
        row = cur.fetchone()
    if not row:
        return None
    existing_name = row[0]
    if existing_name == doc_name:
        return "same_name"
    return f"renamed:{existing_name}"


def ingest_file(file_path: str, doc_name: str, extra_meta: Dict[str, Any] | None = None) -> int | str:
    init_schema()
    chunks, meta_list = paragraph_chunks_with_meta(file_path)
    if not chunks:
        return 0

    conn = get_conn()
    new_hash = meta_list[0]["file_hash"]
    status = _check_hash_globally(conn, new_hash, doc_name)
    conn.close()

    if status == "same_name":
        return "skipped"
    if status and status.startswith("renamed:"):
        old_name = status.split(":", 1)[1]
        return f"duplicate:{old_name}"   # same content already stored under old_name


    embeddings = embed_passages(chunks)

    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM rag_chunks WHERE doc_name = %s;", (doc_name,))
        for chunk, emb, meta in zip(chunks, embeddings, meta_list):
            if extra_meta:
                meta.update(extra_meta)
            cur.execute(
                """INSERT INTO rag_chunks (doc_name, chunk_index, chunk, embedding, metadata)
                   VALUES (%s, %s, %s, %s, %s::jsonb)""",
                (doc_name, meta["chunk_index"], chunk, emb, json.dumps(meta)),
            )
    conn.close()
    return len(chunks)
