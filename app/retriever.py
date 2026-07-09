from typing import List, Dict, Any, Optional
import os
import logging
from db import get_conn, get_table, release_conn
from embedder import embed_query

logger = logging.getLogger("uvicorn.error")

# When enabled, a third RRF leg (pg_trgm ILIKE) is added for technical
# identifiers that plainto_tsquery mangles (e.g. "ErCcsRun837i", "837i").
# Requires pg_trgm extension + GIN index; see db.py for index creation.
_ENABLE_TRIGRAM = os.getenv("ENABLE_TRIGRAM_SEARCH", "").lower() in ("1", "true", "yes")


def rrf_search(
    query: str,
    model: str = "azure",
    top_k: int = 5,
    candidates: int = 100,
    rrf_k: int = 60,
    namespace: Optional[str] = None,
    filter_docs: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Hybrid retrieval: pgvector cosine + Postgres full-text, fused via Reciprocal Rank Fusion.

    Args:
        query:       user query string.
        model:       "azure", "jina", or "clip" — selects which embedding table to query.
        top_k:       number of results to return (capped at 50).
        candidates:  pool size for each leg before fusion.
        rrf_k:       RRF smoothing constant.
        namespace:   restrict search to this namespace (SQL WHERE — not Python post-filter).
        filter_docs: restrict search to these doc_names (SQL WHERE — not Python post-filter).
    """
    top_k = min(top_k, 50)
    table = get_table(model)
    qvec  = embed_query(query, model=model)

    # ── Build WHERE clauses injected into both CTEs ───────────────────────────
    filter_parts: list[str] = []
    filter_vals:  list      = []

    if namespace:
        filter_parts.append("namespace = %s")
        filter_vals.append(namespace)

    if filter_docs:
        placeholders = ", ".join(["%s"] * len(filter_docs))
        filter_parts.append(f"doc_name IN ({placeholders})")
        filter_vals.extend(filter_docs)

    # vec CTE: no pre-existing WHERE — add one if filters exist
    vec_where = ("WHERE " + " AND ".join(filter_parts)) if filter_parts else ""
    # kw CTE: already has WHERE tsv @@ … — append filters with AND
    kw_and    = (" AND " + " AND ".join(filter_parts)) if filter_parts else ""

    # Parameter order for the full query (dense-rank subquery approach):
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
        # trgm params: similarity(%s) + ILIKE %s + filter_vals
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
            SELECT id, SUM(score) AS score FROM (
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM vec
                UNION ALL
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM kw{trgm_union}
            ) s GROUP BY id
        )
        SELECT c.id, c.doc_name, c.namespace, c.chunk_index, c.chunk, c.metadata, f.score
        FROM fused f
        JOIN {table} c ON c.id = f.id
        ORDER BY f.score DESC
        LIMIT %s;
    """

    conn = get_conn()
    try:
        # Use an explicit transaction so SET LOCAL hnsw.iterative_scan applies
        # to the entire query, preventing under-results when filtering inside HNSW.
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SET LOCAL hnsw.iterative_scan = strict_order;")
                cur.execute(sql, params)
                rows = cur.fetchall()
    finally:
        release_conn(conn)

    return [
        {
            "id":          r[0],
            "doc_name":    r[1],
            "namespace":   r[2],
            "chunk_index": r[3],
            "chunk":       r[4],
            "metadata":    r[5],
            "score":       float(r[6]),
        }
        for r in rows
    ]


# ── Surrounding-chunk expansion ───────────────────────────────────────────────

def expand_chunks_with_neighbors(
    hits: List[Dict[str, Any]],
    model: str = "azure",
) -> List[Dict[str, Any]]:
    """Fetch chunk N-1 and N+1 for each retrieved result and merge their text.

    This prevents hallucinations caused by isolated fragments — when an answer
    spans two paragraphs, the LLM now sees the full surrounding context.

    Surrounding text is prepended/appended to each hit's ``chunk`` field with
    clear markers.  The original ``doc_name`` and ``chunk_index`` remain
    unchanged so citations still point to the primary chunk.
    """
    if not hits:
        return hits

    table = get_table(model)

    # Collect (doc_name, namespace, chunk_index±1) tuples we need to fetch.
    existing_keys: set = set()
    for h in hits:
        existing_keys.add((h["doc_name"], h.get("namespace", "default"), h["chunk_index"]))

    needed: set = set()
    for h in hits:
        dn = h["doc_name"]
        ns = h.get("namespace", "default")
        ci = h["chunk_index"]
        if ci > 0:
            key_prev = (dn, ns, ci - 1)
            if key_prev not in existing_keys:
                needed.add(key_prev)
        key_next = (dn, ns, ci + 1)
        if key_next not in existing_keys:
            needed.add(key_next)

    if not needed:
        return hits

    # Build a single parameterised query to fetch all neighbor chunks at once.
    conditions: list[str] = []
    params: list = []
    for dn, ns, ci in needed:
        conditions.append("(doc_name = %s AND namespace = %s AND chunk_index = %s)")
        params.extend([dn, ns, ci])

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT doc_name, namespace, chunk_index, chunk "
                f"FROM {table} WHERE {' OR '.join(conditions)}",
                params,
            )
            rows = cur.fetchall()
    finally:
        release_conn(conn)

    neighbor_map: dict = {(r[0], r[1], r[2]): r[3] for r in rows}

    # Also index chunks already in the result set so we can include
    # retrieved neighbors that happen to be in `hits` already.
    for h in hits:
        key = (h["doc_name"], h.get("namespace", "default"), h["chunk_index"])
        neighbor_map.setdefault(key, h["chunk"])

    enriched: List[Dict[str, Any]] = []
    for h in hits:
        dn = h["doc_name"]
        ns = h.get("namespace", "default")
        ci = h["chunk_index"]

        parts: list[str] = []
        prev_text = neighbor_map.get((dn, ns, ci - 1))
        if prev_text and ci > 0:
            parts.append(f"[preceding context — {dn}#{ci - 1}]\n{prev_text}")
        parts.append(h["chunk"])
        next_text = neighbor_map.get((dn, ns, ci + 1))
        if next_text:
            parts.append(f"[following context — {dn}#{ci + 1}]\n{next_text}")

        expanded = dict(h)
        expanded["chunk"] = "\n\n".join(parts)
        enriched.append(expanded)

    logger.info(
        "expand_chunks: enriched %d hits with %d neighbor chunks",
        len(hits), len(neighbor_map) - len(existing_keys),
    )
    return enriched
