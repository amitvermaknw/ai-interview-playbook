import re
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import torch.nn.functional as F

#Create documents
documents = [
    "Deployment DEP-101 failed with ERR_DB_503",
    "Database connection timeout during deployment",
    "Application unable to establish a database connection",
    "Connection pool exhausted due to excessive requests",
    "Docker image build failed",
    "Kubernetes pod restarted due to memory exhaustion"
]


#Create the BM25 index
def tokenize(text):
    return re.findall(
        r"[a-z0-9]+(?:[-_][a-z0-9]+)*",
        text.lower()
    )


tokenized_documents = [
    tokenize(doc)
    for doc in documents
]

bm25 = BM25Okapi(tokenized_documents)

#Generate document embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

document_embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

print(document_embeddings.shape)

#Implement BM25 search
def keyword_search(query, k=3):
    tokens = tokenize(query)
    scores = bm25.get_scores(tokens)
    indices = np.argsort(-scores)

    return [
        (documents[i], float(scores[i]))
        for i in indices[:k]
        if scores[i] > 0
    ]

results = keyword_search("ERR_DB_503")

for document, score in results:
    print(document, score)



#Implement cosine similarity search
def vector_search(query, k=3):

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    scores = np.dot(
        document_embeddings,
        query_embedding
    )

    indices = np.argsort(-scores)[:k]

    #Also we can use
    # Matrix multiplication (@)
    # scores = document_embeddings @ query_embedding

    #Euclidean distance (L2 distance)
    # distances = np.linalg.norm(
    #     document_embeddings - query_embedding,
    #     axis=1
    # )

    # top_indices = np.argsort(distances)[:5]

    #Element-wise multiplication and summation
    # scores = np.sum(
    #     document_embeddings * query_embedding,
    #     axis=1
    # )

    #PyTorch cosine similarity
    # scores = F.cosine_similarity(
    #     document_embeddings,
    #     query_embedding.unsqueeze(0),
    #     dim=1
    # )

    return [
        (documents[i], float(scores[i]))
        for i in indices
    ]

results = vector_search(
    "Why can't my application connect to the database?"
)

for document, score in results:
    print(document, score)


query = """
DEP-101 failed because the application
could not connect to the database.
"""

keyword_results = keyword_search(query)
vector_results = vector_search(query)

print("BM25 RESULTS")

for doc, score in keyword_results:
    print(doc, round(score, 3))


print("\nVECTOR SEARCH RESULTS")

for doc, score in vector_results:
    print(doc, round(score, 3))