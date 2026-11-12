import uuid
from dataclasses import dataclass

import pytest

from core.config import settings

from retrieval.embedding import EmbeddingService
from retrieval.reranker import Reranker
from retrieval.bm25_search import BM25Index
from retrieval.milvus_repository import MilvusRepository

from services.ingest_service import IngestService
from services.search_service import SearchService


@dataclass
class E2EServices:
    ingest: IngestService
    search: SearchService
    repository: MilvusRepository
    bm25: BM25Index


@pytest.fixture(scope="session")
def embedding_service():
    """
    Load embedding model once per test session.
    """
    return EmbeddingService()


@pytest.fixture(scope="session")
def reranker_service():
    """
    Load reranker model once per test session.
    """
    return Reranker()


@pytest.fixture(scope="session")
def e2e_services(
    embedding_service,
    reranker_service,
):

    collection_name = f"e2e_{uuid.uuid4().hex}"

    bm25 = BM25Index()

    repository = MilvusRepository(
        uri=settings.milvus_uri,
        collection_name=collection_name,
    )
    
    assert repository.client.has_collection(
        collection_name
        ), f"Test collection was not created: {collection_name}"

    ingest = IngestService(
        repository=repository,
        embedding_service=embedding_service,
        bm25_index=bm25,
    )

    search = SearchService(
        embedding_service=embedding_service,
        reranker=reranker_service,
        repository=repository,
        bm25_index=bm25,
    )

    services = E2EServices(
        ingest=ingest,
        search=search,
        repository=repository,
        bm25=bm25,
    )

    yield services

    # Cleanup: delete only the collection created by this test session.
    if repository.client.has_collection(collection_name):
        repository.client.drop_collection(collection_name)