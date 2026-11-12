from rank_bm25 import BM25Okapi
import re
from api.models.schemas import SearchResult, EmbeddedChunk, Chunk

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text.lower())

class BM25Index:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.index: BM25Okapi | None = None
    
    def build(self, chunks: list[Chunk]):
        self.chunks = chunks
        tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
        if not tokenized_corpus:
            self.index = None
            return
        
        self.index = BM25Okapi(tokenized_corpus)
        
        
    def bm25_search(self, query, top_k):
        if self.index is None:
            return []

        tokenized_query = tokenize(query)
        doc_scores = self.index.get_scores(tokenized_query)
        top_indices = doc_scores.argsort()[::-1][:top_k]
        
        result = []
        for index in top_indices:
            if doc_scores[index] <= 0:
                continue
            
            chunk = self.chunks[index]
            result.append(SearchResult(chunk_id=chunk.chunk_id, 
                                    document_id=chunk.document_id,
                                    text=chunk.text, 
                                    score= doc_scores[index],
                                    filename=chunk.filename,
                                    page=chunk.page))
        
        return result
    
    