def context_precision(verdicts: list[int]) -> float:

    hits = 0
    total_precision = 0.0

    for rank, verdict in enumerate(verdicts, start=1):

        if verdict == 1:

            hits += 1

            precision = hits / rank

            total_precision += precision

    if hits == 0:
        return 0.0

    return total_precision / hits


retriever_a = [1, 1, 0, 0, 0]
retriever_b = [0, 0, 0, 1, 1]

print(context_precision(retriever_a))
print(context_precision(retriever_b))