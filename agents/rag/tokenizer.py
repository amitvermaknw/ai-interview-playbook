from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

text = "Database connection failed"

tokens = tokenizer.tokenize(text)

token_id = tokenizer.convert_tokens_to_ids(tokens)

encode = tokenizer(text)

# print(tokens)
# print(token_id)
# print(encode)

print(type(tokenizer).__name__)
print(tokenizer.vocab_size)