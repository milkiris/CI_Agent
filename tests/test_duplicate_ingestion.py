# tests/test_duplicate_ingestion.py

import pytest

from services.ingest_service import IngestService
from retrieval.milvus_repository import MilvusRepository


class MilvusRepositoryForDuplicateTest(MilvusRepository):
    COLLECTION = "test_duplicate_ingestion"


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
async def test_duplicate_ingestion():

    repo = MilvusRepositoryForDuplicateTest(
        uri="http://localhost:19530"
    )

    if repo.client.has_collection(repo.COLLECTION):
        repo.client.drop_collection(repo.COLLECTION)

    repo = MilvusRepositoryForDuplicateTest(
        uri="http://localhost:19530"
    )

    ingest_service = IngestService(
        repository=repo,
        embedding_service=FakeEmbeddingService(),
    )

    pdf_path = "tests/fixtures/test_employee_handbook.pdf"

    # 第一次 ingest
    first_result = await ingest_service.ingest_pdf(pdf_path)

    assert first_result["status"] == "success"

    first_rows = repo.list_chunks()
    first_count = len(first_rows)

    assert first_count > 0

    # 第二次 ingest 同一个 PDF
    second_result = await ingest_service.ingest_pdf(pdf_path)

    assert second_result["status"] == "already_exists"

    second_rows = repo.list_chunks()
    second_count = len(second_rows)

    # 最重要：
    # 第二次 ingest 不应该产生新的 chunks
    assert second_count == first_count

    repo.client.drop_collection(repo.COLLECTION)