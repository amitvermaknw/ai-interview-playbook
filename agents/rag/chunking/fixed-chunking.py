def chunk_text(
    text: str,
    chunk_size: int = 50,
    overlap: int = 10
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("Invalid chunk size")

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid overlap")

    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(text), step):

        end = min(start + chunk_size, len(text))

        chunks.append(text[start:end])

        if end == len(text):
            break

    return chunks