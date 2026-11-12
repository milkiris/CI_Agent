# services/search_services.py
from retrieval.hybrid_search import hybrid_search
# from storage.document_store import DocumentStore
from observability.tracing import get_tracer

tracer = get_tracer(__name__)

class SearchService:
    def __init__(self, embedding_service, reranker, repository, bm25_index):
        self.embedding_service = embedding_service
        self.reranker = reranker
        self.repository = repository
        self.bm25_index = bm25_index
    
    async def search(self, query, top_k, mode="hybrid_rerank"):
        with tracer.start_as_current_span("retrieval.search") as span:
            span.set_attribute("retrieval.top_k", top_k)
            span.set_attribute("retrieval.mode", mode)
        
            query_embedded = self.embedding_service.embed(query)
            
            dense_results = await self.repository.dense_search(query_embedded, top_k)
            sparse_results = self.bm25_index.bm25_search(query, top_k)
            fused_results = hybrid_search(dense_results, sparse_results, top_k)
            
            if mode == "dense":
                results = dense_results
            
            elif mode == "bm25":
                results = sparse_results
                    
            elif mode == "hybrid_rerank":
                results = self.reranker.rerank(query, fused_results, top_k=top_k)
                
        
            elif mode == "hybrid":
                results = fused_results
            
            else:
                raise ValueError(f"Unknown search mode: {mode}")

            span.set_attribute("retrieval.result_count", len(results))
            return results