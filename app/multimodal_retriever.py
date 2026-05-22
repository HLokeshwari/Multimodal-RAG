"""
Multimodal retrieval from the CLIP pgvector table.

Search strategy
---------------
Text chunks and image chunks live together in `pacca_doc_store_clip`, all
in the same CLIP 512-dim unified embedding space.

For TEXT chunks, both signals are useful:
  • vector leg  — CLIP semantic similarity (cross-modal: text query ↔ image semantics)
  • keyword leg — Postgres full-text BM25 (exact term matching in text body)
  → both legs fused with Reciprocal Rank Fusion (RRF), same as existing rrf_search.

For IMAGE chunks, only the vector leg is meaningful.
  • chunk content is "[Image: page_0_img_0]" — BM25 won't match real queries on it.
  → the keyword CTE will simply return no image rows, so the RRF naturally
    scores images from the vector leg only. No separate code path needed.

This means a single hybrid-RRF query over the whole table gives the right
behaviour for both modalities automatically.
"""

from typing import Any, Dict, List, Optional

from db import get_conn, get_table, release_conn
from embedder import clip_embed_query


def multimodal_search(
    query: str,
    top_k: int = 5,
    candidates: int = 30,
    rrf_k: int = 60,
    namespace: Optional[str] = None,
    filter_docs: Optional[List[str]] = None,
    type_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve the most relevant text chunks and/or images for a query using
    hybrid RRF (CLIP vector similarity + Postgres full-text BM25).

    Args:
        query:       Natural-language query string.
        top_k:       Number of results to return.
        candidates:  Pool size for each search leg before RRF fusion.
        rrf_k:       RRF smoothing constant (higher = flatter re-ranking).
        namespace:   Restrict search to this namespace.
        filter_docs: Restrict search to these doc_names.
        type_filter: ``"text"`` — only text chunks,
                     ``"image"`` — only image chunks,
                     ``None`` (default) — both.

    Returns:
        List of result dicts, each containing:
            id, doc_name, namespace, chunk_index, chunk,
            metadata, score (RRF score), type
    """
    table = get_table("clip")
    qvec  = clip_embed_query(query)

    # ── Build shared WHERE filters ────────────────────────────────────────────
    filter_parts: List[str] = []
    filter_vals:  List[Any] = []

    if namespace:
        filter_parts.append("namespace = %s")
        filter_vals.append(namespace)

    if filter_docs:
        placeholders = ", ".join(["%s"] * len(filter_docs))
        filter_parts.append(f"doc_name IN ({placeholders})")
        filter_vals.extend(filter_docs)

    if type_filter:
        filter_parts.append("metadata->>'type' = %s")
        filter_vals.append(type_filter)

    # vec CTE: no pre-existing WHERE → add one when filters exist
    vec_where = ("WHERE " + " AND ".join(filter_parts)) if filter_parts else ""
    # kw CTE:  already has WHERE tsv @@ … → append with AND
    kw_and    = (" AND " + " AND ".join(filter_parts)) if filter_parts else ""

    # Parameter order matches the SQL placeholders below:
    #   vec CTE  → qvec (OVER), *filter_vals, qvec (ORDER BY)
    #   kw CTE   → query (ts_rank OVER), query (tsv @@), *filter_vals, query (ORDER BY)
    #   final    → top_k
    params = (
        [qvec] + filter_vals + [qvec]            # vec CTE
        + [query, query] + filter_vals + [query]  # kw CTE
        + [top_k]                                  # LIMIT
    )

    sql = f"""
        WITH vec AS (
            SELECT id,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS rnk
            FROM {table}
            {vec_where}
            ORDER BY embedding <=> %s
            LIMIT {candidates}
        ),
        kw AS (
            SELECT id,
                   ROW_NUMBER() OVER (
                       ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC
                   ) AS rnk
            FROM {table}
            WHERE tsv @@ plainto_tsquery('english', %s){kw_and}
            ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC
            LIMIT {candidates}
        ),
        fused AS (
            SELECT id, SUM(score) AS score
            FROM (
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM vec
                UNION ALL
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM kw
            ) s
            GROUP BY id
        )
        SELECT c.id, c.doc_name, c.namespace, c.chunk_index, c.chunk, c.metadata, f.score
        FROM fused f
        JOIN {table} c ON c.id = f.id
        ORDER BY f.score DESC
        LIMIT %s;
    """

    conn = get_conn()
    try:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SET LOCAL hnsw.iterative_scan = strict_order;")
                cur.execute(sql, params)
                rows = cur.fetchall()
    finally:
        release_conn(conn)

    results = []
    for r in rows:
        metadata = r[5] or {}
        results.append({
            "id":          r[0],
            "doc_name":    r[1],
            "namespace":   r[2],
            "chunk_index": r[3],
            "chunk":       r[4],
            "metadata":    metadata,
            "score":       float(r[6]),
            "type":        metadata.get("type", "text"),
        })

    return results
