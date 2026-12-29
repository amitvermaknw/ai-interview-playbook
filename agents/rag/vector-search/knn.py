#implement exact KNN without using a vector database.
import numpy as np 

#Example for tutorial purpose
documents = {
    "D1": np.array([0.98, 0.20]),
    "D2": np.array([0.80, 0.60]),
    "D3": np.array([0.60, 0.80]),
    "D4": np.array([0.28, 0.96]),
    "D5": np.array([0.00, 1.00])
}

query = np.array([1.0, 0.0])

def cosign_similarity(a, b):
    return np.dot(a,b) /(
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def exact_knn(query, documents, k=3):
    result = []

    for doc_id, embedding in enumerate(documents):
        score = cosign_similarity(query, embedding)

        result.append((doc_id, score))

    result.sort(key=lambda x: x[1], reverse=True)
    return result

result = exact_knn(query, documents, k=3)

for doc_id, score in result:
    print(doc_id, round(score, 2))

