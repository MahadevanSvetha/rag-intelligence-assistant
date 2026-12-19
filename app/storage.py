
from sqlalchemy import text
from pgvector import Vector

from app.database import engine


def save_chunks(filename: str, chunks: list[dict]) -> int:

    delete_query = text("""
        DELETE FROM document_chunks
        WHERE filename = :filename
    """)

    insert_query = text("""
        INSERT INTO document_chunks (
            filename,
            page_number,
            chunk_text,
            embedding
        )
        VALUES (
            :filename,
            :page_number,
            :chunk_text,
            :embedding
        )
    """)

    with engine.begin() as connection:

        connection.execute(
            delete_query,
            {"filename": filename}
        )

        for chunk in chunks:
            connection.execute(
                insert_query,
                {
                    "filename": filename,
                    "page_number": chunk["page"],
                    "chunk_text": chunk["text"],
                    "embedding": Vector(chunk["embedding"])
                }
            )

    return len(chunks)


def search_chunks(
    query_embedding: list[float],
    question: str,
    limit: int = 3,
    max_distance: float = 0.5
) -> list[dict]:

    search_query = text("""
        WITH query_terms AS (
            SELECT string_agg(
                lexeme,
                ' | ' ORDER BY lexeme
            ) AS terms
            FROM (
                SELECT DISTINCT
                    unnest(
                        tsvector_to_array(
                            to_tsvector('english', :question)
                        )
                    ) AS lexeme
            ) extracted_terms
        ),

        keyword_query AS (
            SELECT to_tsquery(
                'english', terms
            ) AS query
            FROM query_terms
            WHERE terms IS NOT NULL
        ),

        semantic_ranked AS (
            SELECT
                id,
                ROW_NUMBER() OVER (
                    ORDER BY embedding <=> :query_embedding, id
                ) AS rank
            FROM document_chunks
            WHERE embedding IS NOT NULL
              AND embedding <=> :query_embedding <= :max_distance
        ),

        semantic_results AS (
            SELECT id, rank
            FROM semantic_ranked
            WHERE rank <= 10
        ),

        keyword_ranked AS (
            SELECT
                dc.id,
                ROW_NUMBER() OVER (
                    ORDER BY
                        ts_rank_cd(
                            dc.search_vector,
                            kq.query
                        ) DESC,
                        dc.id
                ) AS rank
            FROM document_chunks dc
            CROSS JOIN keyword_query kq
            WHERE dc.search_vector @@ kq.query
        ),

        keyword_results AS (
            SELECT id, rank
            FROM keyword_ranked
            WHERE rank <= 10
        ),

        combined_results AS (
            SELECT
                id,
                SUM(1.0 / (60 + rank)) AS rrf_score
            FROM (
                SELECT id, rank FROM semantic_results
                UNION ALL
                SELECT id, rank FROM keyword_results
            ) AS ranked_results
            GROUP BY id
        )

        SELECT
            dc.id,
            dc.filename,
            dc.page_number,
            dc.chunk_text,
            cr.rrf_score
        FROM combined_results cr
        JOIN document_chunks dc ON dc.id = cr.id
        ORDER BY cr.rrf_score DESC, dc.id
        LIMIT :limit
    """)

    with engine.connect() as connection:

        results = connection.execute(
            search_query,
            {
                "query_embedding": Vector(query_embedding),
                "max_distance": max_distance,
                "question": question,
                "limit": limit
            }
        )

        return [dict(row._mapping) for row in results]


def debug_search_rankings(
    query_embedding: list[float],
    question: str,
    max_distance: float = 0.5
) -> list[dict]:

    debug_query = text("""
        WITH query_terms AS (
            SELECT string_agg(
                lexeme,
                ' | ' ORDER BY lexeme
            ) AS terms
            FROM (
                SELECT DISTINCT
                    unnest(
                        tsvector_to_array(
                            to_tsvector('english', :question)
                        )
                    ) AS lexeme
            ) extracted_terms
        ),

        keyword_query AS (
            SELECT to_tsquery(
                'english', terms
            ) AS query
            FROM query_terms
            WHERE terms IS NOT NULL
        ),

        semantic_ranked AS (
            SELECT
                id,
                ROW_NUMBER() OVER (
                    ORDER BY embedding <=> :query_embedding, id
                ) AS rank
            FROM document_chunks
            WHERE embedding IS NOT NULL
              AND embedding <=> :query_embedding <= :max_distance
        ),

        semantic_results AS (
            SELECT id, rank
            FROM semantic_ranked
            WHERE rank <= 10
        ),

        keyword_ranked AS (
            SELECT
                dc.id,
                ROW_NUMBER() OVER (
                    ORDER BY
                        ts_rank_cd(
                            dc.search_vector,
                            kq.query
                        ) DESC,
                        dc.id
                ) AS rank
            FROM document_chunks dc
            CROSS JOIN keyword_query kq
            WHERE dc.search_vector @@ kq.query
        ),

        keyword_results AS (
            SELECT id, rank
            FROM keyword_ranked
            WHERE rank <= 10
        )

        SELECT
            COALESCE(s.id, k.id) AS chunk_id,
            s.rank AS semantic_rank,
            k.rank AS keyword_rank
        FROM semantic_results s
        FULL OUTER JOIN keyword_results k
            ON s.id = k.id
        ORDER BY
            COALESCE(s.rank, 999),
            COALESCE(k.rank, 999)
    """)

    with engine.connect() as connection:

        results = connection.execute(
            debug_query,
            {
                "query_embedding": Vector(query_embedding),
                "max_distance": max_distance,
                "question": question
            }
        )

        return [dict(row._mapping) for row in results]
