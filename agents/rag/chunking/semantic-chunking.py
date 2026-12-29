from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The payment service failed to connect to the database.",
    "The database connection pool was exhausted.",
    "Increasing the connection pool size resolved the issue.",
    "Kubernetes terminated the application pod.",
    "The container exceeded its allocated memory limit.",
    "Increasing the memory limit prevented further restarts."
]

embedding = model.encode(sentences)

print(embedding.shape)

def cosine_similarity(a, b) -> float:
    dot_product = np.dot(a,b)

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    return float(
        dot_product / (magnitude_a * magnitude_b)
    )

def semantic_chunking(
        sentence: list[str],
        threshold: float = 0.60
) -> list[str]:

    if not sentences:
        return []

    embedding = model.encode(sentences)

    chunks = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):

        similarity = cosine_similarity(
            embedding[i-1],
            embedding[i]
        )

        if similarity < threshold:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i]]
        else: 
            current_chunk.append(sentences[i])


    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks



chunks = semantic_chunking(
    sentences,
    threshold=0.60
)

for i, chunk in enumerate(chunks):
    print(f"Chunk {i + 1}: {chunk}")




"""Implementation using LlamaIndex""""

from llama_index.core import Document
from llama_index.core.node_parser import (SemanticSplitterNodeParser)
from llama_index.embeddings.openai import OpenAIEmbedding

embedding_model = OpenAIEmbedding(
    mode="text-embedding-3-small"
)

splitter = SemanticSplitterNodeParser(
    buffer_size=1,
    breakpoint_percentile_threshold=95,
    embed_model=embedding_model
)

document = Document(
    text=" ".join(sentences)
)

nodes = splitter.get_nodes_from_documents(
    [document]
)

for node in nodes:
    print(node.get_content())