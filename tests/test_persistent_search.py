# tests/test_persistent_search.py

import pytest

from services.ingest_service import IngestService
from retrieval.milvus_repository import MilvusRepository


class MilvusRepositoryForPersistenceTest(MilvusRepository):
    COLLECTION = "test_persistent_search"


class FakeEmbeddingService:
    def embed(self, data):
        # ingest_pdf 传进来的是 list[str]
        if isinstance(data, list):
            embeddings = []

            for text in data:
                vector = [0.0] * 1024

                if "annual leave" in text.lower():
                    vector[0] = 1.0
                else:
                    vector[1] = 1.0

                embeddings.append(vector)

            return embeddings

        # SearchService / query 场景传进来的是 str
        vector = [0.0] * 1024

        if "annual leave" in data.lower():
            vector[0] = 1.0
        else:
            vector[1] = 1.0

        return vector


@pytest.mark.asyncio
async def test_persistent_search():

    uri = "http://localhost:19530"

    # -------------------------
    # 1. 创建第一个 repository
    # -------------------------

    repo1 = MilvusRepositoryForPersistenceTest(
        uri=uri
    )

    # 清理上一次测试残留
    if repo1.client.has_collection(repo1.COLLECTION):
        repo1.client.drop_collection(repo1.COLLECTION)

    # drop 后重新创建 collection
    repo1 = MilvusRepositoryForPersistenceTest(
        uri=uri
    )

    ingest_service = IngestService(
        repository=repo1,
        embedding_service=FakeEmbeddingService(),
    )

    # -------------------------
    # 2. ingest PDF
    # -------------------------

    result = await ingest_service.ingest_pdf(
        "tests/fixtures/test_employee_handbook.pdf"
    )

    assert result["status"] == "success"

    rows = repo1.list_chunks()

    assert len(rows) > 0

    # 保存 document_id，后面验证
    document_id = result["document_id"]

    # -------------------------
    # 3. 不再使用 repo1
    # -------------------------

    del ingest_service
    del repo1

    # -------------------------
    # 4. 创建一个全新的 repository
    # -------------------------

    repo2 = MilvusRepositoryForPersistenceTest(
        uri=uri
    )

    # -------------------------
    # 5. 用新的 repository 搜索
    # -------------------------

    query_embedding = (
        FakeEmbeddingService()
        .embed("annual leave")
    )

    results = await repo2.dense_search(
        query_embedding=query_embedding,
        top_k=5,
    )

    # -------------------------
    # 6. 验证数据仍然存在
    # -------------------------

    assert len(results) > 0

    assert any(
        "annual leave" in result.text.lower()
        for result in results
    )

    assert any(
        result.document_id == document_id
        for result in results
    )

    # -------------------------
    # 7. 最后才清理 collection
    # -------------------------

    repo2.client.drop_collection(
        repo2.COLLECTION
    )