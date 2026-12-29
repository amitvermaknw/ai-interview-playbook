from sentence_transformers import CrossEncoder

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)

query = "How to resolve a database connection timeout?"

documents = [
    "Database connection timeout during deployment",
    "Database connection timeout monitoring dashboard",
    "Increase connection pool size and configure timeout",
    "Database networking architecture"
]

pairs = [
    (query, doc)
    for doc in documents
]

scores = reranker.predict(pairs)

results = sorted(
    zip(documents, scores),
    key=lambda x: x[1],
    reverse=True
)

for doc, score in results:
    print(doc, score)