from typing import List, Dict, Any
from db import get_conn, release_conn
from embedder import embed_query


def rrf_search(query: str, top_k: int = 5, candidates: int = 30, rrf_k: int = 60) -> List[Dict[str, Any]]:
    """Hybrid retrieval: pgvector cosine + Postgres full-text, fused via Reciprocal Rank Fusion."""
    qvec = embed_query(query)
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
            WITH vec AS (
                SELECT id, chunk, doc_name, metadata,
                       ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS rnk
                FROM rag_chunks
                ORDER BY embedding <=> %s
                LIMIT {candidates}
            ),
            kw AS (
                SELECT id, chunk, doc_name, metadata,
                       ROW_NUMBER() OVER (ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC) AS rnk
                FROM rag_chunks
                WHERE tsv @@ plainto_tsquery('english', %s)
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
            SELECT c.id, c.doc_name, c.chunk_index, c.chunk, c.metadata, f.score
            FROM fused f
            JOIN rag_chunks c ON c.id = f.id
            ORDER BY f.score DESC
            LIMIT %s;
            """,
                (qvec, qvec, query, query, query, top_k),
            )
            rows = cur.fetchall()
    finally:
        release_conn(conn)

    return [
        {
            "id": r[0],
            "doc_name": r[1],
            "chunk_index": r[2],
            "chunk": r[3],
            "metadata": r[4],
            "score": float(r[5]),
        }
        for r in rows
    ]


# def vector_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
#     """Pure vector retrieval using cosine similarity (pgvector <=> operator)."""
#     qvec = embed_query(query)
#     conn = get_conn()
#     with conn.cursor() as cur:
#         cur.execute(
#             """
#             SELECT id, doc_name, chunk_index, chunk, metadata,
#                    1 - (embedding <=> %s) AS score
#             FROM rag_chunks
#             ORDER BY embedding <=> %s
#             LIMIT %s;
#             """,
#             (qvec, qvec, top_k),
#         )
#         rows = cur.fetchall()
#     conn.close()
#
#     return [
#         {
#             "id": r[0],
#             "doc_name": r[1],
#             "chunk_index": r[2],
#             "chunk": r[3],
#             "metadata": r[4],
#             "score": float(r[5]),
#         }
#         for r in rows
#     ]


# def hybrid_search(query: str, top_k: int = 5, candidates: int = 30, rrf_k: int = 60) -> List[Dict[str, Any]]:
#     """Hybrid retrieval: pgvector cosine + Postgres full-text, fused via Reciprocal Rank Fusion."""
#     qvec = embed_query(query)
#     conn = get_conn()
#     with conn.cursor() as cur:
#         cur.execute(
#             f"""
#             WITH vec AS (
#                 SELECT id, chunk, doc_name, metadata,
#                        ROW_NUMBER() OVER (ORDER BY embedding <=> %s) AS rnk
#                 FROM rag_chunks
#                 ORDER BY embedding <=> %s
#                 LIMIT {candidates}
#             ),
#             kw AS (
#                 SELECT id, chunk, doc_name, metadata,
#                        ROW_NUMBER() OVER (ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC) AS rnk
#                 FROM rag_chunks
#                 WHERE tsv @@ plainto_tsquery('english', %s)
#                 ORDER BY ts_rank(tsv, plainto_tsquery('english', %s)) DESC
#                 LIMIT {candidates}
#             ),
#             fused AS (
#                 SELECT id, SUM(score) AS score FROM (
#                     SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM vec
#                     UNION ALL
#                     SELECT id, 1.0 / ({rrf_k} + rnk) AS score FROM kw
#                 ) s GROUP BY id
#             )
#             SELECT c.id, c.doc_name, c.chunk_index, c.chunk, c.metadata, f.score
#             FROM fused f
#             JOIN rag_chunks c ON c.id = f.id
#             ORDER BY f.score DESC
#             LIMIT %s;
#             """,
#             (qvec, qvec, query, query, query, top_k),
#         )
#         rows = cur.fetchall()
#     conn.close()
#
#     return [
#         {
#             "id": r[0],
#             "doc_name": r[1],
#             "chunk_index": r[2],
#             "chunk": r[3],
#             "metadata": r[4],
#             "score": float(r[5]),
#         }
#         for r in rows
#     ]
