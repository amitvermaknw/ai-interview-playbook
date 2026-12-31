#Factual correctness

def factual_correctness(
    tp: int,
    fp: int,
    fn: int
) -> float:

    denominator = 2 * tp + fp + fn
    if denominator == 0:
        return 0.0

    return (2 * tp) / denominator


#Answer correctness 
def answer_correctness(
    tp: int,
    fp: int,
    fn: int,
    semantic_similarity: float,
    factual_weight: float = 0.75
) -> float:

    fc = factual_correctness(tp, fp, fn)
    semantic_weight = 1 - factual_weight

    return (
        factual_weight * fc
        + semantic_weight * semantic_similarity
    )


score = answer_correctness(
    tp=2,
    fp=1,
    fn=1,
    semantic_similarity=0.90
)

print(f"{score:.2%}")

# 72.50%