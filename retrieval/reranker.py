# retrieval/reranker
from api.models.schemas import SearchResult
from FlagEmbedding import FlagReranker
from observability.tracing import get_tracer

tracer = get_tracer(__name__)

class Reranker:
    def __init__(self):
        self.model = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True)
        
    def rerank(self, query, documents:list[SearchResult], top_k):
        with tracer.start_as_current_span("retrieval.reranker") as span:
            span.set_attribute("rerank.input_count", len(documents))
            
            pairs = [(query, doc.text) for doc in documents]
            scores = self.model.compute_score(pairs, normalize=True)
            
            reranker_result = []
            for document, score in zip(documents, scores):
                reranker_result.append(SearchResult(chunk_id=document.chunk_id, document_id=document.document_id,text=document.text, score=float(score), filename=document.filename, page=document.page))
            
            reranker_result.sort(key=lambda result: result.score, reverse=True)
            span.set_attribute("rerank.output_count", top_k)
            
            return reranker_result[:top_k]