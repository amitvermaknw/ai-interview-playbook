import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModel.from_pretrained(model_name)
model.eval()

#Prepare the entire document
chunks = [
    "The database connection pool was exhausted.",
    "This caused the payment service deployment to fail.",
    "The team increased its capacity."
]

document = " ".join(chunks)

#Tokenize the entire document
inputs = tokenizer(
    document,
    return_tensors="pt",
    return_offsets_mapping=True,
    return_special_tokens_mask=True,
    truncation=False
)

#Obtain contextualized token representations
offsets = inputs.pop("offset_mapping")[0]
special_tokens = inputs.pop("special_tokens_mask")[0]

with torch.no_grad():
    outputs = model(**inputs)

token_embeddings = outputs.last_hidden_state[0]

print(token_embeddings.shape)

#Find the token indices for each chunk
chunk_spans = []
start = 0
for chunk in chunks:
    end = start + len(chunk)
    chunk_spans.append((start, end))
    start = end + 1

#calculate a vector for every chunk.
late_embeddings = []

for start, end in chunk_spans:
    mask = (
        (offsets[:, 0] < end)
        & (offsets[:, 1] > start)
        & (special_tokens == 0)
    )

    selected_embeddings = token_embeddings[mask]

    if len(selected_embeddings) == 0:
        raise ValueError("Chunk contains no tokens")

    chunk_embedding = selected_embeddings.mean(dim=0)

    chunk_embedding = F.normalize(
        chunk_embedding,
        p=2,
        dim=0
    )

    late_embeddings.append(chunk_embedding)

#Stack the final chunk embeddings
late_embeddings = torch.stack(late_embeddings)
print(late_embeddings.shape)

