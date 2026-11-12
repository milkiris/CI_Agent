from api.models.schemas import SearchResult
from retrieval.reranker import Reranker


def test_reranker():
    reranker = Reranker()

    query = "vacation policy"

    documents = [
        SearchResult(
            chunk_id=2,
            text="Policy HR-1027 describes the company's vacation policy.",
            score=0.0327
        ),
        SearchResult(
            chunk_id=3,
            text="Employees must follow the company information security policy.",
            score=0.0320
        ),
        SearchResult(
            chunk_id=1,
            text="Employees receive 20 days of annual leave every year.",
            score=0.0161
        ),
    ]

    results = reranker.rerank(
        query=query,
        documents=documents,
        top_k=3
    )

    print("\n===== Reranker Results =====")

    for rank, result in enumerate(results, start=1):
        print(
            rank,
            result.chunk_id,
            result.score,
            result.text
        )

    assert len(results) == 3

    # 结果应该按照 reranker score 从高到低排序
    assert results[0].score >= results[1].score
    assert results[1].score >= results[2].score

    # vacation policy 这条应该非常相关
    assert results[0].chunk_id == 2


if __name__ == "__main__":
    test_reranker()