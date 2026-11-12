from retrieval.chunking import chunk_text
from retrieval.embedding import EmbeddingService


content = """
Employees receive 20 days of annual leave.
The company provides health insurance.
Employees may work remotely two days per week.
"""


chunks = chunk_text(content)

print("=== CHUNKS ===")
print("chunk count:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i}:")
    print(chunk)


embedding_service = EmbeddingService()

print("\n=== EMBEDDINGS ===")

for i, chunk in enumerate(chunks):
    embedding = embedding_service.embed(chunk)

    print(f"\nChunk {i}")
    print("embedding type:", type(embedding))
    print("embedding length:", len(embedding))
    print("first 5 values:", embedding[:5])