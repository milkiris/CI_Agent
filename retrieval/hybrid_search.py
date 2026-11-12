from api.models.schemas import SearchResult, EmbeddedChunk
from retrieval.vector_search import similarity_search_topK
from retrieval.bm25_search import BM25Index

def RRF(rankings, k=60, top_k=5):
    # reciprocal_rank_fusion
    scores = {}
    results_by_id = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
            
            results_by_id[chunk_id] = result
    
    ranked_idx = sorted(scores,key=scores.get, reverse=True)
    
    result = []
    for chunk_id in ranked_idx[:top_k]:
        result_flag = results_by_id[chunk_id]
        result.append(SearchResult(chunk_id=result_flag.chunk_id, document_id=result_flag.document_id,text=result_flag.text, score=scores[chunk_id], filename=result_flag.filename, page=result_flag.page))
    
    return result

# def hybrid_search(query, query_embedding, embedded_chunks:list[EmbeddedChunk], top_k):
#     dense_result = similarity_search_topK(query_embedding, embedded_chunks,top_k=top_k)
#     bm25_result = bm25_search(query, embedded_chunks, top_k)
#     fused_result = RRF(rankings=[dense_result, bm25_result], top_k=top_k)
#     return fused_result

def hybrid_search(dense_results, sparse_results, top_k):
    return RRF(
        [dense_results, sparse_results],
        top_k=top_k,
    )
    
     