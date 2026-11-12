# tests/test_ingest_to_rag.py

import pytest

from services.ingest_service import IngestService
from services.search_service import SearchService
from generation.rag_chain import RAGChain
from storage.document_store import DocumentStore
from retrieval.embedding import EmbeddingService
from retrieval.reranker import Reranker
from core.dependencies import document_store


class FakeLLM:
    async def generate(self, query: str, context: str) -> str:
        return f"Context received: {context}"


@pytest.mark.asyncio
async def test_ingest_store_rag_chain():

    # 1. 创建共享依赖
    embedding_service = EmbeddingService()

    ingest_service = IngestService(embedding_service=embedding_service)

    document_store = DocumentStore()
    reranker = Reranker()

    search_service = SearchService(embedding_service=embedding_service, reranker=reranker, document_store=document_store)

    fake_llm = FakeLLM()

    rag_chain = RAGChain(search_service=search_service,llm_service=fake_llm, document_store=document_store)

    # 2. 模拟 /ingest
    content = """
Employees receive 20 days of annual leave every year.
Remote employees may work from home three days per week.
Employees must follow the company information security policy.
"""

    embedded_chunks = ingest_service.ingest(content)

    document_store.add(embedded_chunks)

    # 3. 确认真的存进去了
    stored_chunks = document_store.get_all()

    assert len(stored_chunks) > 0
    assert all(chunk.embedding for chunk in stored_chunks)

    # 4. 模拟 /chat -> RAGChain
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

    # 5. 验证 retrieval 找到了正确内容
    assert len(response.sources) > 0

    assert any(
        "20 days" in source.text
        for source in response.sources
    )

    # FakeLLM 会把 context 原样返回，所以也可以确认
    # RAGChain 确实把检索结果放进了 context
    assert "20 days" in response.answer