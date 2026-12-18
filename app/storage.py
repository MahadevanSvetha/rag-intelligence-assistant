
from sqlalchemy import text

from app.database import engine


def save_chunks(filename: str, chunks: list[dict]) -> int:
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
        for chunk in chunks:
            connection.execute(
                insert_query,
                {
                    "filename": filename,
                    "page_number": chunk["page"],
                    "chunk_text": chunk["text"],
                    "embedding": chunk["embedding"]
                }
            )

    return len(chunks)
