import pytest

from retrieval.milvus_repository import MilvusRepository
from api.models.schemas import EmbeddedChunk


@pytest.mark.asyncio
async def test_milvus_repository_insert_and_search():

    repo = MilvusRepository(
        uri="http://localhost:19530"
    )

    # 为了测试方便，构造两个确定的 1024 维向量
    embedding_1 = [0.0] * 1024
    embedding_1[0] = 1.0

    embedding_2 = [0.0] * 1024
    embedding_2[1] = 1.0

    chunks = [
        EmbeddedChunk(
            chunk_id="test_chunk_1",
            document_id="test_doc_1",
            filename="test.pdf",
            page=1,
            text="Employees receive 20 days of annual leave.",
            embedding=embedding_1,
        ),
        EmbeddedChunk(
            chunk_id="test_chunk_2",
            document_id="test_doc_1",
            filename="test.pdf",
            page=2,
            text="Employees may work remotely.",
            embedding=embedding_2,
        ),
    ]

    await repo.add_chunks(
        embedded_chunks=chunks,
        checksum="test_checksum_123"
    )

    rows = repo.client.query(
        collection_name="knowledge_chunks",
        filter="",
        output_fields=["chunk_id", "text"],
        limit=10,
    )

    print("Milvus rows:", rows)

    results = await repo.dense_search(
        query_embedding=embedding_1,
        top_k=2,
    )

    print("Search results:", results)

    results = await repo.dense_search(
        query_embedding=embedding_1,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].chunk_id == "test_chunk_1"
    assert results[0].text == "Employees receive 20 days of annual leave."
    assert results[0].score > results[1].score