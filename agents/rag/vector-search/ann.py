#Euclidean distance to keep the example easy to understand.

import numpy as np

centroids = {
    "A": np.array([0.0, 0.0]),
    "B": np.array([10.0, 0.0])
}

clusters = {
    "A": {
        "D1": np.array([1.0, 0.0]),
        "D2": np.array([2.0, 0.0]),
        "D3": np.array([4.0, 0.0])
    },
    "B": {
        "D4": np.array([5.1, 0.0]),
        "D5": np.array([8.0, 0.0]),
        "D6": np.array([10.0, 0.0])
    }
}

query = np.array([4.9, 0.0])

def approximate_search(query, k=2):
    closest_cluster = min(
        centroids,
        key=lambda c: distance(query, centroids[c])
    )
    candidates = clusters[closest_cluster]
    results = []

    for doc_id, vector in candidates.items():
        score = distance(query, vector)
        results.append((doc_id, score))

    results.sort(key=lambda x: x[1])
    return results[:k]


results = approximate_search(query, k=2)

for doc_id, score in results:
    print(doc_id, round(score, 2))