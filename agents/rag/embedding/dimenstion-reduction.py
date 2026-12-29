# Suppose we already have embeddings with 1536 dimensions, but we want to reduce storage and retrieval computation.

# Dimensionality reduction converts higher-dimensional vectors into lower-dimensional representations.
#PCA	Project vectors into fewer dimensions while preserving as much variance as possible

from sklearn.decomposition import PCA

pca = PCA(n_components=384)

reduced_embeddings = pca.fit_transform(doc_embeddings)

# For incoming queries:
reduced_query = pca.transform(
    query_embedding.reshape(1, -1)
)