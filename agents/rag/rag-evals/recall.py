def recall_at_k(relevant_docs: set[str], retrieved_docs: list[str], k: int) -> float:
    if not relevent_docs: 
        return 0.0

    top_k = set(retrieved_docs[:k])
    matched_doc = relevant_docs & top_k
    return len(matched_doc)/len(relevant_docs)



# When is Recall important in RAG?
# Recall is particularly important when multiple documents are required to generate a complete answer.

# For example, if the root cause of a deployment failure requires information from three separate incident reports, 
# retrieving only one report may result in an incomplete or incorrect answer.

# High recall reduces the risk of missing important information.