import torch
import torch.nn as nn

embedding = nn.Embedding(
    num_embeddings=50000,
    embedding_dim=768
)

token_id = torch.tensor([1052, 2381, 764])

output = embedding(token_id)

print(output)
print(output.shape)