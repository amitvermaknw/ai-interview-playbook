import pandas as pd

data = {
    "deployment_id": [
        "DEP-101", "DEP-102", "DEP-103", "DEP-104"
    ],
    "service": [
        "Payment", "Order", "Auth", "Payment"
    ],
    "root_cause": [
        "DB timeout",
        "OOMKilled",
        "Expired certificate",
        "Pool exhausted"
    ],
    "duration_minutes": [45, 20, 15, 60]
}

df = pd.DataFrame(data)
records = df.to_dict(orient="records")

print(records)

def row_based_chunking(df: pd.DataFrame) -> list[dict]:

    chunks = []

    for i, row in enumerate(
        df.to_dict(orient="records")
    ):

        content = "\n".join(
            f"{key}: {value}"
            for key, value in row.items()
        )

        chunks.append({
            "content": content,
            "metadata": {
                "chunk_id": f"incident-{i}",
                "deployment_id": row["deployment_id"],
                "service": row["service"],
                "chunk_type": "table_row"
            }
        })

    return chunks


chunks = row_based_chunking(df)