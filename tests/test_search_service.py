from api.models.schemas import EmbeddedChunk
from retrieval.embedding import EmbeddingService
from services.search_service import SearchService


def test_search_service():
    embedding_service = EmbeddingService()

    texts = [
        "Employees receive 20 days of annual leave every year.",
        "Policy HR-1027 describes the company's vacation policy.",
        "Employees must follow the company information security policy.",
        "The cafeteria is open from 8am to 6pm on weekdays.",
        "Remote employees may work from home three days per week."
    ]

    chunks = []

    for chunk_id, text in enumerate(texts, start=1):
        embedding = embedding_service.embed(text)

        chunks.append(
            EmbeddedChunk(
                chunk_id=chunk_id,
                text=text,
                embedding=embedding.tolist()
            )
        )

    search_service = SearchService()

    query = "vacation policy"

    results = search_service.search(
        query=query,
        chunks=chunks,
        top_k=3
    )

    print("\n===== Final Search Results =====")

    for rank, result in enumerate(results, start=1):
        print(
            rank,
            result.chunk_id,
            result.score,
            result.text
        )

    assert len(results) == 3

    returned_ids = [
        result.chunk_id
        for result in results
    ]

    assert 2 in returned_ids
    assert 1 in returned_ids


if __name__ == "__main__":
    test_search_service()