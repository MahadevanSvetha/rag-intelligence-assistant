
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

        # Remove previously stored chunks for this filename
        connection.execute(
            delete_query,
            {"filename": filename}
        )

        # Insert the newly processed chunks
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
    limit: int = 3,
    max_distance: float = 0.5
) -> list[dict]:

    search_query = text("""
        SELECT
            id,
            filename,
            page_number,
            chunk_text,
            embedding <=> :query_embedding AS distance
        FROM document_chunks
        WHERE embedding IS NOT NULL
          AND embedding <=> :query_embedding <= :max_distance
        ORDER BY embedding <=> :query_embedding
        LIMIT :limit
    """)

    with engine.connect() as connection:
        results = connection.execute(
            search_query,
            {
                "query_embedding": Vector(query_embedding),
                "max_distance": max_distance,
                "limit": limit
            }
        )

        return [dict(row._mapping) for row in results]
