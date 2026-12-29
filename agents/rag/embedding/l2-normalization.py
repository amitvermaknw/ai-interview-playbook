import numpy as np

a = np.array([3, 4])

#Vector magnitude
#|a\|=\sqrt{3^2+4^2}=5 - Using the pythagorean theorem

magnitude = np.linalg.norm(a)

#L2 normalization
#a=[3/5,\ 4/5]=[0.6,\ 0.8]
normalized_a = a / np.linalg.norm(a)

#Euclidean distance
distance = np.linalg.norm(a-b)

print(magnitude)
print(normalized_a)

#Normalization in Sentence Transformers
embeddings = model.encode(
    documents,
    normalize_embeddings=True
)

#Setting normalize_embeddings=True ensures that the returned nonzero vectors are scaled to unit length.