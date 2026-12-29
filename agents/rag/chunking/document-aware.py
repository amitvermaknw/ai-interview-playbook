markdown_text = """
# CI/CD Troubleshooting Guide

## Database Connection Failure

### Symptoms
The payment service experiences database connection timeouts.

### Root Cause
The connection pool has reached its maximum capacity.

### Resolution
Increase the connection pool size after verifying database capacity.

## Kubernetes Memory Failure

### Symptoms
Application pods are restarting repeatedly.

### Root Cause
Container memory usage exceeds the allocated limit.

### Resolution
Investigate memory usage and adjust container resource limits.
"""

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

headers_to_split_on = [
    ("#", "document_title"),
    ("##", "section"),
    ("###", "subsection")
]

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=True
)

sections = header_splitter.split_text(markdown_text)

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

final_chunks = recursive_splitter.split_documents(sections)
