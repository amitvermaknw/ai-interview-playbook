#Step 1 — Retrieve using a bi-encoder
import numpy as np

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

bi_encoder = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Database connection timed out due to firewall rules.",
    "Database connections were exhausted due to connection leaks.",
    "Kubernetes pod crashed due to memory exhaustion.",
    "Database connection pool configuration was updated.",
    "Jenkins deployment failed due to expired credentials."
]

query = "Why was the database connection pool exhausted?"

doc_embeddings = bi_encoder.encode(
    documents,
    normalize_embeddings=True
)

query_embedding = bi_encoder.encode(
    query,
    normalize_embeddings=True
)

scores = doc_embeddings @ query_embedding

top_indices = np.argsort(-scores)[:3]

candidates = [
    documents[i] for i in top_indices
]

#Step 2 — Create query-document pairs
pairs = [
    (query, document)
    for document in candidates
]

#list might look like this 
# [
#     (query, candidate_1),
#     (query, candidate_2),
#     (query, candidate_3)
# ]

#Use a cross-encoder
cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

rerank_scores = cross_encoder.predict(pairs)

#Notice the difference:
bi_encoder.encode(documents)

cross_encoder.predict(pairs)

# - encode() returns embeddings.
# - predict() returns relevance scores for the input pairs.

# Sort reranked resultswfeezsez34zip(candidates, rerank_scores),
    key=lambda item: item[1],
    reverse=True
)

for document, score in ranked_results:
    print(f"{score:.3f} - {document}")