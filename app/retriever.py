from typing import List, Dict, Any, Optional
from db import get_conn, get_table, release_conn
from embedder import embed_query


def rrf_search(
    query: str,
    model: str = "azure",
    top_k: int = 5,
    candidates: int = 30,
    rrf_k: int = 60,
    namespace: Optional[str] = None,
    filter_docs: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Hybrid retrieval: pgvector cosine + Postgres full-text, fused via Reciprocal Rank Fusion.

    Args:
        query:       user query string.
        model:       "azure" or "jina" — selects which embedding table to query.
        top_k:       number of results to return.
        candidates:  pool size for each leg before fusion.
        rrf_k:       RRF smoothing constant.
        namespace:   restrict search to this namespace (SQL WHERE — not Python post-filter).
        filter_docs: restrict search to these doc_names (SQL WHERE — not Python post-filter).
    """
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

    # Parameter order for the full query:
    #   vec CTE  → qvec (OVER), *filter_vals, qvec (ORDER BY)
    #   kw CTE   → query (OVER), query (WHERE tsv @@), *filter_vals, query (ORDER BY)
    #   final    → top_k
    params = (
        [qvec] + filter_vals + [qvec]          # vec CTE
        + [query, query] + filter_vals + [query] # kw CTE
        + [top_k]                                # LIMIT
    )

    sql = f"""
        WITH vec AS (
            SELECT id, chunk, doc_name, namespace, metadata,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS rnk
            FROM {table}
            {vec_where}
            ORDER BY embedding <=> %s
            LIMIT {candidates}
        ),
        kw AS (
            SELECT id, chunk, doc_name, namespace, metadata,
                   ROW_NUMBER() OVER (ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC) AS rnk
            FROM {table}
            WHERE tsv @@ plainto_tsquery('english', %s){kw_and}
            ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC
            LIMIT {candidates}
        ),
        fused AS (
            SELECT id, SUM(score) AS score FROM (
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM vec
                UNION ALL
                SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM kw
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
