#Create a table:
CREATE TABLE incidents (
    id INT PRIMARY KEY,
    description TEXT,
    embedding vector(2)
);

#Insert our six sample embeddings:
INSERT INTO incidents VALUES
    (1, 'Database timeout', '[1,1]'),
    (2, 'Connection failure', '[2,1]'),
    (3, 'Connection pool exhausted', '[3,1]'),
    (4, 'Docker build failed', '[8,1]'),
    (5, 'Dependency failure', '[9,1]'),
    (6, 'Compilation error', '[10,1]');

#Create an IVF index
CREATE INDEX idx_incidents_ivf
ON incidents
USING ivfflat (embedding vector_l2_ops)
WITH (lists = 2);

# Parameter	        Meaning
# ivfflat	        IVF indexing algorithm
# embedding	        Column containing our vectors
# vector_l2_ops	    Euclidean distance
# lists = 2	        Create two clusters



#Search the IVF index
SET ivfflat.probes = 1;

SELECT
    id,
    description,
    embedding <-> '[2.8,1]'::vector AS distance
FROM incidents
ORDER BY embedding <-> '[2.8,1]'::vector
LIMIT 2;


# 16. Why does PostgreSQL call it IVFFlat?
# IVFFlat combines two concepts:
# - IVF: Clusters vectors and selects candidate lists.
# - Flat: Searches full vector representations within those selected lists.


#calculate cluster suggested by postgresql 
import math

def calculate_lists(total_embeddings: int) -> int:
    if total_embeddings <= 1_000_000:
        return max(1, total_embeddings // 1000)

    return math.ceil(math.sqrt(total_embeddings))

print(calculate_lists(1_000_000))
print(calculate_lists(5_000_000))
