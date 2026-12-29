def recall_at_k(exact_results, approximate_results, k):
    expected = set(exact_results[:k])
    retrieved = set(approximate_results[:k])

    if not expected:
        return None

    return len(expected & retrieved) / len(expected)

exact_results = ["D1", "D2", "D3", "D4", "D5"]
ivf_results = ["D1", "D2", "D3", "D4", "D8"]
recall = recall_at_k(exact_results, ivf_results, 5)

print(f"Recall@5: {recall:.0%}")


#Measuring latency in Python
import time

start = time.perf_counter()
results = search_vector_database(query)
end = time.perf_counter()
latency_ms = (end - start) * 1000
print(f"Latency: {latency_ms:.2f} ms")