from api.models.schemas import EmbeddedChunk
from retrieval.embedding import EmbeddingService
from retrieval.hybrid_search import hybrid_search,RRF
from retrieval.vector_search import similarity_search_topK
from retrieval.bm25_search import bm25_search



def test_hybrid_search():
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

    query = "vacation policy"

    query_embedding = embedding_service.embed(query)

    # Dense
    dense_results = similarity_search_topK(
        query_embedding=query_embedding,
        embedded_chunks=chunks,
        top_k=3
    )

    print("\n===== Dense Results =====")

    for rank, result in enumerate(dense_results, start=1):
        print(
            rank,
            result.chunk_id,
            result.score,
            result.text
        )

    # BM25
    bm25_results = bm25_search(
        query=query,
        embedded_chunks=chunks,
        top_k=3
    )

    print("\n===== BM25 Results =====")

    for rank, result in enumerate(bm25_results, start=1):
        print(
            rank,
            result.chunk_id,
            result.score,
            result.text
        )

    # RRF
    hybrid_results = RRF(
        rankings=[
            dense_results,
            bm25_results
        ],
        top_k=3
    )

    print("\n===== Hybrid / RRF Results =====")

    for rank, result in enumerate(hybrid_results, start=1):
        print(
            rank,
            result.chunk_id,
            result.score,
            result.text
        )

    assert len(hybrid_results) == 3

    returned_ids = [
        result.chunk_id
        for result in hybrid_results
    ]

    assert 1 in returned_ids
    assert 2 in returned_ids


if __name__ == "__main__":
    test_hybrid_search()