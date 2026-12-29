# if BM25 and cosine scores are not comparable or cannot combined then we use RRF 
# To have the rank position instead of raw scores

from collections import defaultdict

def reciprocal_rank_fusion(
    keyword_results,
    vector_results,
    c=60,
    top_k=5
):
    scores = defaultdict(float)
    for results in [keyword_results, vector_results]:
        for rank, doc_id in enumerate(results, start=1):
            scores[doc_id] += 1 / (c + rank)
    
    return sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]


keyword_results = ["D1", "D3", "D2"]
vector_results = ["D3", "D2", "D4"]
results = reciprocal_rank_fusion(
    keyword_results,
    vector_results
)
print(results)

# output
# [
#     ("D3", 0.03252),
#     ("D2", 0.03200),
#     ("D1", 0.01639),
#     ("D4", 0.01587)
# ]