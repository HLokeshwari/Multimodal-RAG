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
import os

from db import get_conn, get_table, release_conn
from embedder import clip_embed_query

_ENABLE_TRIGRAM = os.getenv("ENABLE_TRIGRAM_SEARCH", "").lower() in ("1", "true", "yes")


def multimodal_search(
    query: str,
    top_k: int = 5,
    candidates: int = 100,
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
        top_k:       Number of results to return (capped at 50).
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
    top_k = min(top_k, 50)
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

    # Parameter order (dense-rank subquery approach):
    #   vec subquery → qvec (distance), *filter_vals
    #   kw subquery  → query (ts_rank), query (tsv @@), *filter_vals
    #   trgm subquery (optional) → query (ILIKE), *filter_vals
    #   final        → top_k
    params = (
        [qvec] + filter_vals                    # vec subquery
        + [query, query] + filter_vals           # kw subquery
    )

    # ── Optional trigram CTE for technical identifiers ────────────────────────
    trgm_cte = ""
    trgm_union = ""
    if _ENABLE_TRIGRAM:
        trgm_where = f"WHERE chunk ILIKE '%%' || %s || '%%'"
        if filter_parts:
            trgm_where += " AND " + " AND ".join(filter_parts)
        trgm_cte = f""",
        trgm AS (
            SELECT id,
                   ROW_NUMBER() OVER (ORDER BY similarity(chunk, %s) DESC) AS rnk
            FROM (
                SELECT id, chunk
                FROM {table}
                {trgm_where}
                LIMIT {candidates}
            ) t
        )"""
        trgm_union = f"""
                UNION ALL
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM trgm"""
        params += [query, query] + filter_vals

    params += [top_k]  # LIMIT

    # Dense ranking: ROW_NUMBER is applied AFTER the LIMIT/filter subquery
    # so ranks are always 1, 2, 3, ... (no gaps from filtered-out rows).
    sql = f"""
        WITH vec AS (
            SELECT id,
                   ROW_NUMBER() OVER (ORDER BY dist) AS rnk
            FROM (
                SELECT id, embedding <=> %s AS dist
                FROM {table}
                {vec_where}
                ORDER BY dist
                LIMIT {candidates}
            ) v
        ),
        kw AS (
            SELECT id,
                   ROW_NUMBER() OVER (ORDER BY score DESC) AS rnk
            FROM (
                SELECT id, ts_rank(tsv, plainto_tsquery('english', %s)) AS score
                FROM {table}
                WHERE tsv @@ plainto_tsquery('english', %s){kw_and}
                ORDER BY score DESC
                LIMIT {candidates}
            ) k
        ){trgm_cte},
        fused AS (
            SELECT id, SUM(score) AS score
            FROM (
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM vec
                UNION ALL
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM kw{trgm_union}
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
