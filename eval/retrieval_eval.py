from eval.dataset import eval_documents,eval_cases
from services.search_service import SearchService
from api.models.schemas import EmbeddedChunk
from core.dependencies import search_service,embedding_service,document_store

def recall_at_k(retrivied_idx:list[int],relevant_idx:list[int], k:int) -> float:
    top_k_ids = retrivied_idx[:k]
    relevant_set = set(relevant_idx)
    retrivied_set = set(top_k_ids)
    intersection_set = retrivied_set.intersection(relevant_set)
    recall = len(intersection_set)/len(relevant_idx)
    
    return recall

def reciprocal_rank(retrivied_idx:list[int],relevant_idx:list[int]) -> float:
    relevant_set = set(relevant_idx)
    
    for rank, chunk_id in enumerate(retrivied_idx, start=1):
        if chunk_id in relevant_set:
            return 1.0 / (rank)
        
    return 0.0

# async def evaluate_pipeline(pipeline_name:str, search_service: SearchService,eval_cases, mode, k: int = 5):
#     recalls = []
#     reciprocal_ranks = []

#     for case in eval_cases:
#         query = case["query"]
#         relevant_idx = case["relevant_chunk_ids"]
#         results = await search_service.search(query, k, mode=mode)

#         retrieved_idx = [result.chunk_id for result in results]

#         recall = recall_at_k(retrivied_idx=retrieved_idx, relevant_idx=relevant_idx, k=k)
#         rr = reciprocal_rank(retrivied_idx=retrieved_idx, relevant_idx=relevant_idx, k=k)

#         recalls.append(recall)
#         reciprocal_ranks.append(rr)


#     mean_recall = sum(recalls) / len(recalls)
#     mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

#     print(f"\n{pipeline_name}")
#     print("----------------------")
#     print(f"Recall@{k}: {mean_recall:.4f}")
#     print(f"MRR:      {mrr:.4f}")

#     return {"pipeline": pipeline_name, f"recall@{k}": mean_recall, "mrr": mrr,}


async def evaluate_pipeline(
    pipeline_name,
    search_service,
    eval_cases,
    mode,
):
    recall_1_scores = []
    recall_3_scores = []
    recall_5_scores = []
    reciprocal_ranks = []

    for case in eval_cases:
        query = case["query"]
        relevant_ids = case["relevant_chunk_ids"]

        # 一定要取至少 Top 5，
        # 因为后面要同时计算 R@1 / R@3 / R@5
        results = await search_service.search(
            query=query,
            top_k=5,
            mode=mode,
        )

        retrieved_ids = [
            result.chunk_id
            for result in results
        ]

        recall_1 = recall_at_k(retrivied_idx=retrieved_ids, relevant_idx=relevant_ids, k=1)

        recall_3 = recall_at_k(retrivied_idx=retrieved_ids, relevant_idx=relevant_ids, k=3)

        recall_5 = recall_at_k(retrivied_idx=retrieved_ids, relevant_idx=relevant_ids, k=5)

        rr = reciprocal_rank(retrivied_idx=retrieved_ids, relevant_idx=relevant_ids)

        recall_1_scores.append(recall_1)
        recall_3_scores.append(recall_3)
        recall_5_scores.append(recall_5)
        reciprocal_ranks.append(rr)
        
        print("----------------------")
    
        print(f"\nQuery: {query}")
        print(f"Relevant: {relevant_ids}")
        print(f"Retrieved: {retrieved_ids}")
        print(f"R@1: {recall_1}")
        print(f"R@3: {recall_3}")
        print(f"R@5: {recall_5}")
        print(f"RR: {rr}")

    mean_recall_1 = sum(recall_1_scores) / len(recall_1_scores)
    mean_recall_3 = sum(recall_3_scores) / len(recall_3_scores)
    mean_recall_5 = sum(recall_5_scores) / len(recall_5_scores)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    


    print(f"\n{pipeline_name}")
    print("----------------------")
    print(f"Recall@1: {mean_recall_1:.4f}")
    print(f"Recall@3: {mean_recall_3:.4f}")
    print(f"Recall@5: {mean_recall_5:.4f}")
    print(f"MRR:      {mrr:.4f}")

    return {
        "pipeline": pipeline_name,
        "recall@1": mean_recall_1,
        "recall@3": mean_recall_3,
        "recall@5": mean_recall_5,
        "mrr": mrr,
    }

async def main():
    embedded_chunks = []

    for doc in eval_documents:
        embedding = embedding_service.embed(doc["text"])
# TODO：
# 修改
        embedded_chunks.append(
            EmbeddedChunk(
                chunk_id=doc["chunk_id"],
                text=doc["text"],
                embedding=embedding,
            )
        )

    document_store.add(embedded_chunks)

    results = []

    modes = [
        "dense",
        "bm25",
        "hybrid",
        "hybrid_rerank",
    ]

    for mode in modes:
        result = await evaluate_pipeline(
            pipeline_name=mode,
            search_service=search_service,
            eval_cases=eval_cases,
            mode=mode,
        )

        results.append(result)

    print("\n==================================================")
    print("Retrieval Comparison")
    print("==================================================")

    print(
        f"{'Pipeline':<22} "
        f"{'R@1':<10} "
        f"{'R@3':<10} "
        f"{'R@5':<10} "
        f"{'MRR':<10}"
    )

    for result in results:
        print(
            f"{result['pipeline']:<22} "
            f"{result['recall@1']:<10.4f} "
            f"{result['recall@3']:<10.4f} "
            f"{result['recall@5']:<10.4f} "
            f"{result['mrr']:<10.4f}"
        )
        
if __name__ == "__main__":
    import asyncio
    asyncio.run(main())