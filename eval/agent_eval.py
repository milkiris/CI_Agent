# eval/agent_eval.py

import asyncio
import time

from core.dependencies import agent_runtime, llm_service

from eval.agent_dataset import (
    AGENT_EVAL_CASES,
    MULTI_TURN_EVAL_CASES,
)

from eval.agent_metrics import (
    tool_selection_correct,
    count_argument_validity,
    argument_validity,
    reference_answer_match,
    average_agent_steps,
    average_tool_calls,
    max_step_failure_rate,
    latency_percentiles,
)

from eval.trajectory_eval import evaluate_trajectory
from eval.judge import LLMJudge

import uuid

run_id = uuid.uuid4().hex[:8]


# =========================================================
# Single-turn evaluation
# =========================================================

async def evaluate_single_turn(case):
    """
    Run one independent single-turn evaluation case.
    """

    conversation_id = f"eval-{run_id}-{case.case_id}"

    start = time.perf_counter()

    result = await agent_runtime.run(
        conversation_id=conversation_id,
        user_message=case.query,
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    actual_tools = [
        step.tool_name
        for step in result.steps
    ]

    tool_correct = tool_selection_correct(
        expected_tools=case.expected_tools,
        actual_tools=actual_tools,
    )

    trajectory = evaluate_trajectory(
        expected_tools=case.expected_tools,
        steps=result.steps,
    )

    valid_argument_calls, total_argument_calls = (
    count_argument_validity(result.steps)
    )

    reference_answer = reference_answer_match(
        expected_answer=case.expected_answer,
        actual_answer=result.answer,
    )

    return {
        "case_id": case.case_id,
        "category": case.category,
        "query": case.query,

        "expected_tools": case.expected_tools,
        "expected_answer": case.expected_answer,

        "actual_tools": actual_tools,
        "tool_selection_correct": tool_correct,

        "valid_argument_calls": valid_argument_calls,
        "total_argument_calls": total_argument_calls,

        "reference_answer_match": reference_answer,

        "trajectory": trajectory,

        "answer": result.answer,
        "agent_result": result,

        "latency_ms": latency_ms,
        "error": result.error,
        
        "task_success": None
    }


async def evaluate_single_turn_cases():
    """
    Run all independent single-turn cases.
    """

    results = []

    for case in AGENT_EVAL_CASES:
        result = await evaluate_single_turn(case)
        results.append(result)

    return results


# =========================================================
# Multi-turn evaluation
# =========================================================

async def evaluate_multi_turn(case):
    """
    Run one multi-turn conversation.

    All turns intentionally share the same conversation_id
    so ConversationStore + ContextBuilder are evaluated.
    """

    # Include run_id to avoid conversation history
    # leaking across different evaluation runs.
    conversation_id = f"eval-{run_id}-{case.case_id}"

    turn_results = []

    for turn_index, turn in enumerate(case.turns, start=1):

        start = time.perf_counter()

        result = await agent_runtime.run(
            conversation_id=conversation_id,
            user_message=turn.query,
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        actual_tools = [
            step.tool_name
            for step in result.steps
        ]

        # -------------------------------------------------
        # Tool selection
        # -------------------------------------------------

        tool_correct = tool_selection_correct(
            expected_tools=turn.expected_tools,
            actual_tools=actual_tools,
        )

        # -------------------------------------------------
        # Tool argument validity
        # -------------------------------------------------

        valid_argument_calls, total_argument_calls = (
            count_argument_validity(result.steps)
        )

        # -------------------------------------------------
        # Reference answer match
        # -------------------------------------------------

        reference_answer = reference_answer_match(
            expected_answer=turn.expected_answer,
            actual_answer=result.answer,
        )

        # -------------------------------------------------
        # Trajectory evaluation
        # -------------------------------------------------

        trajectory = evaluate_trajectory(
            expected_tools=turn.expected_tools,
            steps=result.steps,
        )

        # -------------------------------------------------
        # Store turn-level result
        # -------------------------------------------------

        turn_results.append({
            "turn": turn_index,
            "query": turn.query,

            "expected_tools": turn.expected_tools,
            "expected_answer": turn.expected_answer,

            "actual_tools": actual_tools,
            "tool_selection_correct": tool_correct,

            "valid_argument_calls": valid_argument_calls,
            "total_argument_calls": total_argument_calls,

            "reference_answer_match": reference_answer,

            "trajectory": trajectory,

            "answer": result.answer,
            "agent_result": result,

            "latency_ms": latency_ms,
            "error": result.error,

            # Filled later by LLM-as-a-Judge
            "task_success": None,
        })

    return {
        "case_id": case.case_id,
        "category": case.category,
        "conversation_id": conversation_id,
        "turns": turn_results,
    }
    

async def evaluate_multi_turn_cases():
    """
    Run all multi-turn evaluation cases.
    """

    results = []

    for case in MULTI_TURN_EVAL_CASES:
        result = await evaluate_multi_turn(case)
        results.append(result)

    return results


# =========================================================
# Full evaluation
# =========================================================

async def evaluate_all():
    """
    Run the complete Day 13 evaluation dataset.
    """

    single_turn_results = await evaluate_single_turn_cases()

    multi_turn_results = await evaluate_multi_turn_cases()

    return {
        "single_turn": single_turn_results,
        "multi_turn": multi_turn_results,
    }


# =========================================================
# Entry point
# =========================================================

# async def main():

#     results = await evaluate_all()

#     # Day 13 next steps:
#     #
#     # 1. aggregate deterministic metrics
#     # 2. aggregate trajectory metrics
#     # 3. calculate latency p50 / p95
#     # 4. run LLM-as-a-Judge
#     # 5. print / save evaluation report

#     print(
#         f"Single-turn cases: "
#         f"{len(results['single_turn'])}"
#     )

#     print(
#         f"Multi-turn cases: "
#         f"{len(results['multi_turn'])}"
#     )

def extract_evidence(agent_result) -> list[str]:
    evidence = []

    for step in agent_result.steps:
        if step.tool_name == "search_knowledge_base":
            if step.observation:
                evidence.append(str(step.observation))

    return evidence


async def main():

    results = await evaluate_all()

    # =====================================================
    # 1. Flatten all evaluation runs
    # =====================================================

    single_turn_results = results["single_turn"]

    multi_turn_results = [
        {
            **turn,
            "case_id": case_result["case_id"],
            "category": case_result["category"],
        }
        for case_result in results["multi_turn"]
        for turn in case_result["turns"]
    ]

    all_results = (
        single_turn_results
        + multi_turn_results
    )

    total_cases = len(all_results)

    if total_cases == 0:
        print("No evaluation results.")
        return

    # =====================================================
    # 2. Deterministic Metrics
    # =====================================================

    # -------------------------
    # Tool Selection Accuracy
    # -------------------------

    tool_selection_accuracy = (
        sum(
            1
            for result in all_results
            if result["tool_selection_correct"]
        )
        / total_cases
    )

    # -------------------------
    # Argument Validity
    # -------------------------

    total_valid_calls = sum(
        result.get("valid_argument_calls", 0)
        for result in all_results
    )

    total_argument_calls = sum(
        result.get("total_argument_calls", 0)
        for result in all_results
    )

    argument_validity_score = argument_validity(
        total_valid_calls,
        total_argument_calls,
    )

    # -------------------------
    # Task Success
    # -------------------------

    reference_results = [
        result["reference_answer_match"]
        for result in all_results
        if result["reference_answer_match"] is not None
    ]

    reference_answer_rate = (
        sum(reference_results)
        / len(reference_results)
        if reference_results
        else None
    )
    
    trajectory_correct_order = (
        sum(
            1
            for result in all_results
            if result["trajectory"].correct_order
        )
        / total_cases
    )

    # =====================================================
    # 3. Efficiency Metrics
    # =====================================================

    
    avg_agent_steps = average_agent_steps(
    all_results
    )

    avg_tool_calls = average_tool_calls(
        all_results
    )

    max_step_failure_rate_value = max_step_failure_rate(all_results)
    

    total_duplicate_calls = sum(
        result["trajectory"].duplicate_calls
        for result in all_results
    )

    total_tool_calls = sum(
        result.get("tool_calls", 0)
        for result in all_results
    )

    duplicate_tool_call_rate = (
        total_duplicate_calls / total_tool_calls
        if total_tool_calls > 0
        else 0.0
    )




    # =====================================================
    # 4. Trajectory Metrics
    # =====================================================

    trajectory_exact_match = (
        sum(
            1
            for result in all_results
            if result["trajectory"].exact_match
        )
        / total_cases
    )

    unnecessary_calls = sum(
        result["trajectory"].unnecessary_calls
        for result in all_results
    )

    # =====================================================
    # 5. Latency
    # =====================================================

    latencies = [
        result["latency_ms"]
        for result in all_results
    ]

    p50_ms, p95_ms = latency_percentiles(latencies)

    p50_seconds = p50_ms / 1000
    p95_seconds = p95_ms / 1000

    # =====================================================
    # 6. LLM Judge
    # =====================================================

    # Day 13 Step 3:

    judge = LLMJudge(llm_service)

    for result in all_results:

        evidence = extract_evidence(
            result["agent_result"]
        )

        try:
            judge_score = await judge.evaluate(
                query=result["query"],
                answer=result["answer"],
                reference_answer=result["expected_answer"],
                evidence=evidence,
                category=result["category"],
            )

            result["judge"] = judge_score
            result["judge_error"] = None

        except Exception as exc:

            result["judge"] = None
            result["judge_error"] = str(exc)

            print(
                f"[Judge Error] "
                f"case={result['case_id']} "
                f"error={exc}"
            )

    
    def average_judge_metric(
        judge_results,
        metric: str,
    ):
        scores = [
            getattr(judge_result, metric)
            for judge_result in judge_results
            if getattr(judge_result, metric) is not None
        ]

        if not scores:
            return None

        return sum(scores) / len(scores)
            
    judge_results = [
        result["judge"]
        for result in all_results
        if result.get("judge") is not None
    ]


    avg_correctness = average_judge_metric(
        judge_results,
        "correctness",
    )

    avg_groundedness = average_judge_metric(
        judge_results,
        "groundedness",
    )

    avg_completeness = average_judge_metric(
        judge_results,
        "completeness",
    )

    # avg_citation_support = average_judge_metric(
    #     judge_results,
    #     "citation_support",
    # )

    avg_abstention_correctness = average_judge_metric(
        judge_results,
        "abstention_correctness",
    )

    # =====================================================
    # 6.5 Debug Report
    # =====================================================

    
    print()
    print("=" * 60)
    print("Per-Case Trajectory")
    print("=" * 60)

    for result in all_results:

        print()
        print(f"Case: {result.get('case_id', 'multi-turn')}")

        if "turn" in result:
            print(f"Turn: {result['turn']}")

        print(f"Query: {result['query']}")

        print(
            f"Expected tools: "
            f"{result['expected_tools']}"
        )

        # ## 把所有case 中的step一步步print出来
        # for i, step in enumerate(
        #     result["agent_result"].steps,
        #     start=1,
        # ):
        #     print(
        #         f"  Step {i}: "
        #         f"{step.tool_name} "
        #         f"{step.arguments}"
        #     )
            
        #     print(
        #         f"  Observation: "
        #         f"{step.observation}"
        #     )
            
        # print(f"Expected answer: {result['expected_answer']}")
        # print(f"Actual answer:   {result['answer']}")

        print(
            f"Exact match:    "
            f"{result['trajectory'].exact_match}"
        )

        print(
            f"Unnecessary:    "
            f"{result['trajectory'].unnecessary_calls}"
        )
        


        print(
            f"Duplicate:      "
            f"{result['trajectory'].duplicate_calls}"
        )
    
    # =====================================================
    # 7. Report
    # =====================================================

    print()
    print("=" * 40)
    print("Agent Evaluation")
    print("=" * 40)
    print()

    print(f"Cases:                      {total_cases}")

    print()
    print("Deterministic")
    print("-" * 40)

    print(
        f"Tool Selection Accuracy     "
        f"{tool_selection_accuracy * 100:.1f}%"
    )

    print(
        f"Argument Validity           "
        f"{argument_validity_score * 100:.1f}%"
    )

    if reference_answer_rate is None:
        reference_answer_display = "N/A"
    else:
        reference_answer_display = (
            f"{reference_answer_rate * 100:.1f}%"
        )

    print(
        f"reference_answer_match_rate "
        f"{reference_answer_display}"
    )

    print()
    print("Efficiency")
    print("-" * 40)

    print(
        f"Avg Agent Steps             "
        f"{avg_agent_steps:.2f}"
    )

    print(
        f"Avg Tool Calls              "
        f"{avg_tool_calls:.2f}"
    )

    print(
        f"Duplicate Tool Call Rate    "
        f"{duplicate_tool_call_rate * 100:.1f}%"
    )

    print(
        f"Max-Step Failure Rate       "
        f"{max_step_failure_rate_value * 100:.1f}%"
    )
    
    print(  
        f"Trajectory Correct Order      "
        f"{trajectory_correct_order * 100:.1f}%"
    )
    
    print()
    print("Trajectory")
    print("-" * 40)

    print(
        f"Exact Match                 "
        f"{trajectory_exact_match * 100:.1f}%"
    )

    print(
        f"Unnecessary Calls           "
        f"{unnecessary_calls}"
    )

    print()
    print("Latency")
    print("-" * 40)

    print(
        f"p50                         "
        f"{p50_seconds:.1f}s"
    )

    print(
        f"p95                         "
        f"{p95_seconds:.1f}s"
    )

    print()
    print("LLM Judge")
    print("-" * 40)

    if judge_results:

        print(
            f"Correctness                 "
            f"{avg_correctness:.2f} / 2"
        )

        print(
            f"Groundedness                "
            f"{avg_groundedness:.2f} / 2"
        )

        print(
            f"Completeness                "
            f"{avg_completeness:.2f} / 2"
        )

        if avg_abstention_correctness is not None:
            print(
                f"Abstention Correctness           "
                f"{avg_abstention_correctness:.2f} / 2"
            )
        else:
            print(
                f"Citation Support            "
                f"N/A"
            )

    else:

        print("Correctness                 N/A")
        print("Groundedness                N/A")
        print("Completeness                N/A")
        print("Citation Support            N/A")


if __name__ == "__main__":
    asyncio.run(main())
    