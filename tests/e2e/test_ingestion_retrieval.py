from pathlib import Path

import pytest


@pytest.mark.asyncio
async def test_ingest_then_search(e2e_services):

    # =====================================================
    # 1. Test PDF
    # =====================================================

    pdf_path = (
        Path(__file__).parent.parent
        / "fixtures"
        / "e2e_policy.pdf"
    )

    assert pdf_path.exists()

    # =====================================================
    # 2. Ingest PDF
    # =====================================================

    ingest_result = await e2e_services.ingest.ingest_pdf(
        file_path=str(pdf_path),
        filename="e2e_policy.pdf",
    )

    assert ingest_result["status"] in {"success","already_exists"}
    if ingest_result["status"] == "success":
        assert ingest_result["chunks"] > 0

    document_id = ingest_result["document_id"]

    # =====================================================
    # 3. Verify Persistent Storage
    # =====================================================

    assert e2e_services.repository.document_exists(
        checksum=__import__(
            "ingestion.checksum",
            fromlist=["calculate_sha256"],
        ).calculate_sha256(str(pdf_path))
    )

    # =====================================================
    # 4. Verify BM25 Index
    # =====================================================

    # bm25 = e2e_services.bm25

    # print("\n=== BM25 DEBUG ===")

    # print("Corpus size:", len(bm25.chunks))

    # print("Annual IDF:", bm25.index.idf.get("annual"))
    # print("Leave IDF:", bm25.index.idf.get("leave"))

    # scores = bm25.index.get_scores(["annual", "leave"])

    # print("Raw BM25 scores:", scores)



    bm25_results = e2e_services.bm25.bm25_search(
    query="entitled annual leave",
    top_k=5,
    )

    assert len(bm25_results) > 0

    assert any(
        result.document_id == document_id
        and "17 days" in result.text.lower()
        for result in bm25_results
    )

    # =====================================================
    # 5. Hybrid Retrieval + Reranker
    # =====================================================

    results = await e2e_services.search.search(
        query="How many days of annual leave do employees receive?",
        top_k=5,
        mode="hybrid_rerank",
    )

    assert len(results) > 0

    assert any(
        "17 days" in result.text.lower()
        for result in results
    )

    # =====================================================
    # 6. Verify Metadata
    # =====================================================

    assert any(
        result.document_id == document_id
        and result.filename == "e2e_policy.pdf"
        and result.page >= 1
        for result in results
    )