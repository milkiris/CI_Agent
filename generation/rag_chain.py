from generation.llm import LLMService
from services.search_service import SearchService
from api.models.schemas import RAGResponse, EmbeddedChunk

class RAGChain:

    def __init__(self, search_service: SearchService, llm_service: LLMService):
        self.search_service = search_service
        self.llm_service = llm_service
    
    def build_context(self, documents):
        # 把list[SearchResult]改成text
        
        context_parts = []
        for i, doc in enumerate(documents, start=1):
            context_parts.append(
                 f"""[{i}] 
                Content: {doc.text}
                Source: {doc.filename}
                Page: {doc.page}"""
            )

        return "\n\n".join(context_parts)
    
    async def answer(self, query: str) -> RAGResponse:
        documents = await self.search_service.search(query=query, top_k=5)

        context = self.build_context(documents)
        answer = await self.llm_service.generate(query=query, context=context)

        return RAGResponse(answer=answer, sources=documents)