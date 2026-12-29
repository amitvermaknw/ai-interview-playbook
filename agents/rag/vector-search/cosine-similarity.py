import numpy as np
from sentence_transformers import SentenceTransformer

# Implement cosine similarity search
def vector_search(query, k=3):

    #Generate document embeddings
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )


    document_embeddings = model.encode(
        documents,
        normalize_embeddings=True
    )

    scores = np.dot(
        document_embeddings,
        query_embedding
    )

    indices = np.argsort(-scores)[:k]

    return [
        (documents[i], float(scores[i]))
        for i in indices
    ]

results = vector_search(
    "Why can't my application connect to the database?"
)

for document, score in results:
    print(document, score)