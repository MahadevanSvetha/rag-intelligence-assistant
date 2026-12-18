
from app.embeddings import generate_embedding


def process_chunks(chunks: list[dict]) -> list[dict]:
    processed_chunks = []

    for chunk in chunks:
        text = chunk["text"]

        embedding = generate_embedding(text)

        processed_chunk = {
            "page": chunk["page"],
            "text": text,
            "embedding": embedding
        }

        processed_chunks.append(processed_chunk)

    return processed_chunks
