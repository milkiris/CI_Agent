import numpy as np
from api.models.schemas import EmbeddedChunk,SearchResult

def cos_sim(embedding1, embedding2):
    similarities = embedding1 @ embedding2.T
    return similarities

def similarity_search_topK(query_embedding, embedded_chunks: list[EmbeddedChunk],top_k=2):
    document_embeddings = np.array([chunk.embedding for chunk in embedded_chunks])
    scores = cos_sim(query_embedding, document_embeddings)

    top_indices = np.argsort(scores)[::-1][:top_k]
    
    results = []
    for index in top_indices:
        chunk = embedded_chunks[index]
        results.append(SearchResult(chunk_id=chunk.chunk_id, text=chunk.text, score=scores[index]))
        
    return results