import torch 
import torch.nn as nn

embedding = nn.Embedding(
    num_embedding=50000,
    embedding_dim=768
)

tokens_id = torch.tensor([1003, 2004, 523, 234])
output = embedding(tokens_id)
print(output.shape)


#RAG 
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Database connection pool exhausted",
    "Kubernetes container exceeded memory limit",
    "Database connection timed out"
]

#Generate the normalization document 
doc_embedding = model.encode(
    documents,
    normalize_embeddings=True
)

#Generate normalize query embedding
query_embedding = model.encode(
    "Unable to connect to the database",
    normalize_embeddings=True
)

#Calculate similarity
score = doc_embedding @ query_embedding

#Sort by highest similarity
ranked_indices = np.argsort(-score)
for index in ranked_indices:
    print(f"{scores[index]:.4f} - {documents[index]}")