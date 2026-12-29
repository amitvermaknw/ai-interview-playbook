
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
import numpy as np
from sentence_transformers import SentenceTransformer


parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

parent_store = {}
child_chunks = []

text = """
The payment service deployment failed in production.
The application could not establish a database connection.

The investigation revealed that the database connection
pool was exhausted because inactive connections were
not being released.

The engineering team fixed the connection cleanup logic
and increased the pool capacity after validating database
resources. The deployment succeeded.
"""

parents = parent_splitter.split_text(text)

for i, parent in enumerate(parents):
    parent_id= f"DEP-101-P-{i}"
    parent_store[parent_id] = parents
    
    children = child_splitter.split_text(parent)

    for j, child in enumerate(children):

        child_chunks.append({
            "child_id": f"{parent_id}-C{j}",
            "parent_id": parent_id,
            "content": child
        })

#Generate child embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")

child_texts = [
    child["content"]
    for child in child_chunks
]

embeddings = model.encode(
    child_texts,
    normalize_embeddings=True
)

#Perform similarity search
def search_children(
    query: str,
    top_k: int = 3
) -> list[dict]:

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    scores = embeddings @ query_embedding

    #np.argsort(scores)	Return indices ordered by ascending score.
    #[::-1]	Reverse into descending order.
    #[:top_k]	Select the highest-scoring results.
    indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            **child_chunks[i],
            "score": float(scores[i])
        }
        for i in indices
    ]

#Retrieve parent documents
def retrieve_parents(
    query: str,
    top_k: int = 3
) -> list[dict]:

    matched_children = search_children(
        query,
        top_k
    )

    seen = set()
    results = []

    for child in matched_children:

        parent_id = child["parent_id"]

        if parent_id in seen:
            continue

        seen.add(parent_id)

        results.append({
            "parent_id": parent_id,
            "content": parent_store[parent_id],
            "score": child["score"]
        })

    return results


#execute
results = retrieve_parents(
    "How to resolve database connection pool exhaustion?"
)

for result in results:
    print(result)



#Implementation using LangChain

from langchain_classic.retrievers import (
    ParentDocumentRetriever
)

from langchain_core.stores import InMemoryStore
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20
)

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = InMemoryVectorStore(
    embedding=embedding_model
)

docstore = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    parent_splitter=parent_splitter,
    child_splitter=child_splitter,
    search_kwargs={"k": 5}
)

documents = [
    Document(
        page_content=text,
        metadata={
            "deployment_id": "DEP-101",
            "service": "payment-service",
            "environment": "production"
        }
    )
]

retriever.add_documents(documents)

results = retriever.invoke(
    "How to resolve connection pool exhaustion?"
)

for document in results:
    print(document.page_content)
    print(document.metadata)