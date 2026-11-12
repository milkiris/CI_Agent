# tests/test_metadata_preserved.py

import pytest

from services.ingest_service import IngestService
from retrieval.milvus_repository import MilvusRepository


class MilvusRepositoryForMetadataTest(MilvusRepository):
    COLLECTION = "test_metadata_preserved"


class FakeEmbeddingService:
    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]

        embeddings = []

        for _ in texts:
            vector = [0.0] * 1024
            vector[0] = 1.0
            embeddings.append(vector)

        return embeddings


@pytest.mark.asyncio
async def test_metadata_preserved():

    repo = MilvusRepositoryForMetadataTest(
        uri="http://localhost:19530"
    )

    # 清理旧测试 collection
    if repo.client.has_collection(repo.COLLECTION):
        repo.client.drop_collection(repo.COLLECTION)

    # 重新创建
    repo = MilvusRepositoryForMetadataTest(
        uri="http://localhost:19530"
    )

    ingest_service = IngestService(
        repository=repo,
        embedding_service=FakeEmbeddingService(),
    )

    result = await ingest_service.ingest_pdf(
        "tests/fixtures/test_employee_handbook.pdf"
    )

    assert result["status"] == "success"

    rows = repo.list_chunks()

    assert len(rows) > 0

    first_chunk = rows[0]

    # metadata 没有在 ingestion → Milvus 过程中丢失
    assert first_chunk["document_id"]
    assert first_chunk["filename"] == "test_employee_handbook.pdf"
    assert first_chunk["page"] is not None
    assert first_chunk["page"] >= 1
    assert first_chunk["text"]

    # 所有 chunk 应属于同一个 document
    document_ids = {
        row["document_id"]
        for row in rows
    }

    assert len(document_ids) == 1

    # Milvus 里的 document_id 应该和 ingest 返回的一致
    assert first_chunk["document_id"] == result["document_id"]

    # 清理
    repo.client.drop_collection(repo.COLLECTION)