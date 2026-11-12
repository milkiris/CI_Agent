# tests/test_pdf_ingestion.py

import pytest

from services.ingest_service import IngestService
from retrieval.milvus_repository import MilvusRepository


class PdfTestMilvusRepository(MilvusRepository):
    COLLECTION = "test_pdf_ingestion"


class FakeEmbeddingService:
    def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = []

        for _ in texts:
            vector = [0.0] * 1024
            vector[0] = 1.0
            embeddings.append(vector)

        return embeddings


@pytest.mark.asyncio
async def test_pdf_ingestion():

    repo = PdfTestMilvusRepository(
        uri="http://localhost:19530"
    )

    # 保证测试开始前 collection 是干净的
    if repo.client.has_collection(repo.COLLECTION):
        repo.client.drop_collection(repo.COLLECTION)

    # drop 后重新创建
    repo = PdfTestMilvusRepository(
        uri="http://localhost:19530"
    )

    embedding_service = FakeEmbeddingService()

    ingest_service = IngestService(
        repository=repo,
        embedding_service=embedding_service,
    )

    # 真实测试 PDF
    result = await ingest_service.ingest_pdf(
        "tests/fixtures/test_employee_handbook.pdf"
    )

    # 1. ingest 本身成功
    assert result["status"] == "success"
    assert result["chunks"] > 0

    # 2. Milvus 中真的存在 chunks
    rows = repo.list_chunks()

    assert len(rows) > 0

    # 3. metadata 正确
    assert rows[0]["filename"] == "test_employee_handbook.pdf"
    assert rows[0]["page"] >= 1

    # 4. 文本确实来自 PDF
    texts = [row["text"] for row in rows]

    assert any(
        "annual leave" in text.lower()
        for text in texts
    )

    # 清理测试 collection
    repo.client.drop_collection(repo.COLLECTION)