import numpy as np

a = np.array([3, 5])
b = np.array([6, 6])

#calculate the cosine similarity
#1. dot product of a and b
#2. Magnitude of the a and b 
#3. multiply magnitude of a & b
#4. divided with dot product of a and b

similarity = np.dot(a, b) / (
    np.linalg.norm(a) * np.linalg.norm(b)
)

print(similarity)

# Cosine similarity vs cosine distance
# Vector databases often return cosine distance rather than cosine similarity.

# Cosine distance=1-Cosine similarity

# Remember:
# - Higher cosine similarity is better.
# - Lower cosine distance is better.