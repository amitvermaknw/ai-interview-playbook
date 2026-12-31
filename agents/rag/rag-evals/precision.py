def precision_at_k(relevant_docs: set[str], retrieved_docs: list[str], k:int) -> float:
    if k<=0:
        return 0.0

    top_k = set(retrieved_docs[:k])
    matched_doc = relevant_docs & top_k

    return len(matched_doc)/k


precision = precision_at_k(relevant_docs, retrieved_docs, 5)
print(f"Precision@5: {precision:.2%}")


# When is Precision important in RAG?
# Low precision means that we are sending a lot of irrelevant context to the LLM.

# This can result in:
# - Unnecessary input tokens and higher costs.
# - Increased processing latency.
# - Distracting information in the context window.
# - Potentially incorrect or ungrounded answers.
# High precision ensures that a greater proportion of the retrieved context is relevant.