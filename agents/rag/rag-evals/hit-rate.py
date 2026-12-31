# Hit Rate measures whether the retriever found at least one relevant document in the top K results.

def hit_at_k(
    relevant_docs: set[str],
    retrieved_docs: list[str],
    k: int
) -> int:

    top_k = set(retrieved_docs[:k])

    matched_docs = relevant_docs & top_k

    return int(bool(matched_docs))