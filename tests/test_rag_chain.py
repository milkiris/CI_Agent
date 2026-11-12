# tests/test_rag_chain.py

import pytest


from generation.llm import LLMService
from generation.rag_chain import RAGChain
from services.search_service import SearchService
from retrieval.embedding import EmbeddingService
from api.models.schemas import EmbeddedChunk



@pytest.mark.asyncio
async def test_rag_chain_answer():

    texts = [
        "Employees receive 20 days of annual leave every year.",
        "Remote employees may work from home three days per week.",
        "Employees must follow the company information security policy.",
    ]

    search_service = SearchService()
    embedding_service = EmbeddingService()
    
    chunks = [
        EmbeddedChunk(
            chunk_id=i,
            text=text,
            embedding= embedding_service.embed(text)
        )

        for i, text in enumerate(texts, start=1)
    ]
    
    search_service = SearchService()
    llm = LLMService()

    rag_chain = RAGChain(search_service=search_service, llm_service=llm, chunks=chunks)

    query = "How many days of annual leave do employees receive?"

    response = await rag_chain.answer(query)

    print("\nRAG Answer:")
    print(response.answer)

    print("\nSources:")
    for source in response.sources:
        print(
            source.chunk_id,
            source.score,
            source.text
        )

    assert response.answer
    assert isinstance(response.answer, str)
    assert "20" in response.answer

    assert len(response.sources) > 0

if __name__ == "__main__":
    import asyncio
    asyncio.run(test_rag_chain_answer())