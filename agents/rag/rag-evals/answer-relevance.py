from pydantic import BaseModel
import numpy as np


class GeneratedQuestions(BaseModel):
    questions: list[str]


#Generate hypothetical questions
def generate_questions(answer: str) -> list[str]:

    evaluator = llm.with_structured_output(
        GeneratedQuestions
    )

    result = evaluator.invoke(
        f"""
        Generate three questions that can be
        answered using the following answer.

        Do not introduce new information.
        Answer:
        {answer}
        """
    )

    return result.questions

#Calculate cosine similarity
def cosine_similarity(a, b):

    a = np.array(a)
    b = np.array(b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)

#Calculate Answer Relevance
def answer_relevance(
    question: str,
    answer: str
) -> float:

    generated_questions = generate_questions(answer)

    if not generated_questions:
        return 0.0

    original_embedding = embedding_model.embed_query(
        question
    )

    generated_embeddings = embedding_model.embed_documents(
        generated_questions
    )

    scores = []

    for embedding in generated_embeddings:
        score = cosine_similarity(
            original_embedding,
            embedding
        )
        scores.append(score)

    return sum(scores) / len(scores)


#Execute
question = """
How can I resolve the database connection timeout?
"""

answer = """
Restart the application and fix the database
connection leak.
"""

score = answer_relevance(question, answer)

print(f"Answer Relevance: {score:.2f}")