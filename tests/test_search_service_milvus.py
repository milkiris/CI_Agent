# tests/test_search_service_milvus.py

import pytest

from api.models.schemas import EmbeddedChunk, SearchResult
from retrieval.milvus_repository import MilvusRepository
from retrieval.bm25_search import BM25Index
from services.search_service import SearchService


class MilvusRepositoryForTest(MilvusRepository):
    COLLECTION = "test_search_service_milvus"


class FakeEmbeddingService:
    def embed(self, text: str) -> list[float]:
        vector = [0.0] * 1024

        if "annual leave" in text.lower():
            vector[0] = 1.0
        else:
            vector[1] = 1.0

        return vector


class FakeReranker:
    def rerank(
        self,
        query,
        documents: list[SearchResult],
        top_k
    ):
        return documents[:top_k]


@pytest.mark.asyncio
async def test_search_service_milvus_dense():

    repo = MilvusRepositoryForTest(
        uri="http://localhost:19530"
    )

    if repo.client.has_collection(repo.COLLECTION):
        repo.client.drop_collection(repo.COLLECTION)

    repo = MilvusRepositoryForTest(
        uri="http://localhost:19530"
    )

    chunks = [
        EmbeddedChunk(
            chunk_id="test_chunk_1",
            document_id="test_doc_1",
            filename="test.pdf",
            page=1,
            text="Employees receive 20 days of annual leave.",
            embedding=[1.0] + [0.0] * 1023,
        ),
        EmbeddedChunk(
            chunk_id="test_chunk_2",
            document_id="test_doc_1",
            filename="test.pdf",
            page=2,
            text="Employees may work remotely.",
            embedding=[0.0, 1.0] + [0.0] * 1022,
        ),
    ]

    await repo.add_chunks(
        embedded_chunks=chunks,
        checksum="test_search_checksum",
    )

    search_service = SearchService(
        embedding_service=FakeEmbeddingService(),
        reranker=FakeReranker(),
        repository=repo,
        bm25_index=BM25Index(),
    )

    results = await search_service.search(
        query="annual leave",
        top_k=2,
        mode="dense",
    )

    assert len(results) == 2
    assert results[0].chunk_id == "test_chunk_1"
    assert results[0].text == "Employees receive 20 days of annual leave."
    assert results[0].score > results[1].score

    repo.client.drop_collection(repo.COLLECTION)