
from app.embeddings import generate_embedding
from app.storage import debug_search_rankings


question = "What experience does this candidate have with Python?"

# Convert the question into an embedding
question_embedding = generate_embedding(question)

# Run semantic and keyword searches separately
results = debug_search_rankings(
    query_embedding=question_embedding,
    question=question
)

print("\n--- INDIVIDUAL SEARCH RANKINGS ---")

for result in results:
    print(
        f"Chunk ID: {result['chunk_id']} | "
        f"Semantic rank: {result['semantic_rank']} | "
        f"Keyword rank: {result['keyword_rank']}"
    )
