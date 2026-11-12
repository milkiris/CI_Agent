from retrieval.embedding import EmbeddingService
from retrieval.vector_search import similarity_search_topK
from api.models.schemas import EmbeddedChunk
import numpy as np


embedding_service = EmbeddingService()

texts = [
    "Employees receive 20 days of annual leave.",
    "The company provides health insurance.",
    "Employees may work remotely two days per week.",
    "Employees receive free parking.",
    "Unused vacation days can be carried over."
]

embedded_chunks = []

for i, text in enumerate(texts):
    embedding = embedding_service.embed(text)

    embedded_chunks.append(
        EmbeddedChunk(
            chunk_id=i,
            text=text,
            embedding=embedding
        )
    )

query = "How many vacation days do employees get?"

query_embedding =  np.array(embedding_service.embed(query))

results = similarity_search_topK(
    query_embedding=query_embedding,
    embedded_chunks=embedded_chunks,
    top_k=2
)

print("=== SEARCH RESULTS ===")

for result in results:
    print(result)
    
assert len(results) == 2
assert results[0].score >= results[1].score
assert "annual leave" in results[0].text.lower()