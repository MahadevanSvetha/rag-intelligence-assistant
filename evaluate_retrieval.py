
from app.embeddings import generate_embedding
from app.storage import debug_search_rankings, search_chunks


# Manually labelled relevant chunks from the RAG paper.
# These are evaluation labels, not automatically generated answers.
TEST_CASES = [
    {
        "question": "How does RAG combine parametric and non-parametric memory?",
        "relevant_ids": {80, 81, 110, 111, 112},
    },
    {
        "question": "How does the RAG retriever compare with BM25?",
        "relevant_ids": {91, 92},
    },
    {
        "question": "What happens when RAG retrieves more documents?",
        "relevant_ids": {98, 99},
    },
    {
        "question": "How does RAG update its knowledge without retraining?",
        "relevant_ids": {92, 98, 110, 111},
    },
    {
        "question": "What results did RAG achieve on open-domain question answering?",
        "relevant_ids": {68, 69, 74},
    },
    {
        "question": "What is the weather in Singapore today?",
        "relevant_ids": set(),
    },
]


K = 5


def calculate_metrics(ranked_ids, relevant_ids):
    if not relevant_ids:
        return None, None, None

    top_k = ranked_ids[:K]

    relevant_found = sum(
        1 for chunk_id in top_k
        if chunk_id in relevant_ids
    )

    recall = relevant_found / len(relevant_ids)
    precision = relevant_found / K

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant_ids:
            reciprocal_rank = 1 / rank
            break

    return recall, precision, reciprocal_rank


def main():
    methods = ["Semantic", "Keyword", "Hybrid"]

    totals = {
        method: {"recall": 0, "precision": 0, "mrr": 0, "count": 0}
        for method in methods
    }

    for test in TEST_CASES:
        question = test["question"]
        relevant_ids = test["relevant_ids"]

        print("\n" + "=" * 70)
        print("QUESTION:", question)

        embedding = generate_embedding(question)

        debug_results = debug_search_rankings(
            query_embedding=embedding,
            question=question,
        )

        hybrid_results = search_chunks(
            query_embedding=embedding,
            question=question,
            limit=10,
        )

        semantic_ids = [
            row["chunk_id"]
            for row in debug_results
            if row["semantic_rank"] is not None
        ]
        semantic_ids.sort(
            key=lambda chunk_id: next(
                row["semantic_rank"]
                for row in debug_results
                if row["chunk_id"] == chunk_id
            )
        )

        keyword_ids = [
            row["chunk_id"]
            for row in debug_results
            if row["keyword_rank"] is not None
        ]
        keyword_ids.sort(
            key=lambda chunk_id: next(
                row["keyword_rank"]
                for row in debug_results
                if row["chunk_id"] == chunk_id
            )
        )

        hybrid_ids = [row["id"] for row in hybrid_results]

        rankings = {
            "Semantic": semantic_ids,
            "Keyword": keyword_ids,
            "Hybrid": hybrid_ids,
        }

        for method, ranked_ids in rankings.items():
            print(f"\n{method} top {K}:", ranked_ids[:K])

            if not relevant_ids:
                print("Metrics: N/A (no relevant chunks labelled)")
                continue

            recall, precision, mrr = calculate_metrics(
                ranked_ids,
                relevant_ids,
            )

            totals[method]["recall"] += recall
            totals[method]["precision"] += precision
            totals[method]["mrr"] += mrr
            totals[method]["count"] += 1

            print(
                f"Recall@{K}: {recall:.2f} | "
                f"Precision@{K}: {precision:.2f} | "
                f"Reciprocal Rank: {mrr:.2f}"
            )

    print("\n" + "=" * 70)
    print("AVERAGE RETRIEVAL METRICS")
    print("=" * 70)

    for method in methods:
        count = totals[method]["count"]

        if count == 0:
            continue

        print(
            f"{method:10} | "
            f"Recall@{K}: {totals[method]['recall'] / count:.3f} | "
            f"Precision@{K}: {totals[method]['precision'] / count:.3f} | "
            f"MRR: {totals[method]['mrr'] / count:.3f}"
        )


if __name__ == "__main__":
    main()
