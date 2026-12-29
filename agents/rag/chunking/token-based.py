import tiktoken

tokenizer = tiktoken.encoding_for_model(
    "text-embedding-3-small"
)

text = "Database connection timoeout occurred"

tokens = tokenizer.encode(text)

print(tokens)
print(len(tokens))


def token_chunking(text: str, chunk_size: int=512, overlap: int=64) -> list[str]:
    if not 0 <=overlap <chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    tokens = tokenizer.encode_ordinary(text)
    chunk = []
    step = chunk_size - overlap

    for start in range(0, len(tokens), step):
        end = min (start+chunk_size, len(tokens))

        chunk_tokens = tokens[start: end]

        #decode tokens into text
        chunk_text = tokenizer.decode(chunk_tokens, errors="strict")

        chunk.append(chunk_text)

        if end == len(tokens):
            break

    return chunk


text = """
Database connection timeout occurred during deployment.

Root cause: Connection pool exhausted.

Resolution: Increase connection pool size and
investigate unclosed database connections.
"""

chunks = chunk_by_tokens(
    text,
    chunk_size=15,
    overlap=5
)

for i, chunk in enumerate(chunks):
    print(f"Chunk {i + 1}: {chunk}")
    print(f"Token count: {len(tokenizer.encode(chunk))}")