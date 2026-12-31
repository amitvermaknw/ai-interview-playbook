#Define evaluation metrics
def evaluate_retrieval(
    relevant_docs: set[str],
    retrieved_docs: list[str],
    k: int
) -> dict[str, float]:

    if k <= 0:
        raise ValueError("K must be greater than zero")

    top_k = set(retrieved_docs[:k])

    matched_docs = relevant_docs & top_k

    num_matched = len(matched_docs)

    recall = (
        num_matched / len(relevant_docs)
        if relevant_docs else 0.0
    )

    precision = num_matched / k

    hit = float(num_matched > 0)

    return {
        "recall": recall,
        "precision": precision,
        "hit": hit
    }


#Create an evaluation dataset
evaluation_dataset = [
    {
        "query": "Database connection timeout",
        "relevant_docs": {"D1", "D3", "D5"},
        "retrieved_docs": ["D1", "D2", "D3", "D4", "D6"]
    },
    {
        "query": "JWT authentication failure",
        "relevant_docs": {"D4"},
        "retrieved_docs": ["D2", "D4", "D5", "D6", "D7"]
    },
    {
        "query": "Memory overflow",
        "relevant_docs": {"D7"},
        "retrieved_docs": ["D1", "D2", "D3", "D4", "D5"]
    }
]

#Evaluate all queries
def evaluate_dataset(
    dataset: list[dict],
    k: int
) -> dict[str, float]:

    results = []

    for item in dataset:

        metrics = evaluate_retrieval(
            relevant_docs=item["relevant_docs"],
            retrieved_docs=item["retrieved_docs"],
            k=k
        )

        results.append(metrics)

    n = len(results)

    if n == 0:
        raise ValueError("Evaluation dataset is empty")

    return {
        f"recall@{k}": sum(
            r["recall"] for r in results
        ) / n,

        f"precision@{k}": sum(
            r["precision"] for r in results
        ) / n,

        f"hit_rate@{k}": sum(
            r["hit"] for r in results
        ) / n
    }

#Execute the evaluation
results = evaluate_dataset(
    evaluation_dataset,
    k=5
)

for metric, value in results.items():
    print(f"{metric}: {value:.2%}")




#F1 score
def f1_score(precision: float, recall: float) -> float:

    if precision + recall == 0:
        return 0.0

    return 2 * (precision * recall) / (precision + recall)


print(f1_score(0.75, 0.60))

# 0.6666666666666666