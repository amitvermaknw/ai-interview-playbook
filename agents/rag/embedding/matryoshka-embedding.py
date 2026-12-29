import numpy as np

# Original 1536-dimensional embedding
full_embedding = model.encode(text)

# Retain the first 256 dimensions
small_embedding = full_embedding[:256]

# Normalize the shortened vector
small_embedding = small_embedding / np.linalg.norm(
    small_embedding
)