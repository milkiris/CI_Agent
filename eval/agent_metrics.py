# eval/agent_metrics.py
from dataclasses import dataclass
from agent.state import AgentStep
import json
import numpy as np


def tool_selection_correct(
    expected_tools: list[str],
    actual_tools: list[str],
) -> bool:
    """
    Check whether the agent selected the expected tool types.

    Order and duplicate calls are intentionally ignored here.
    They are evaluated separately by trajectory metrics.
    """
    expected_set = set(expected_tools)
    actual_set = set(actual_tools)

    if not expected_set:
        return not actual_set

    return expected_set.issubset(actual_set)


ARGUMENT_ERRORS = {
    "invalid_json",
    "validation_error",
}


def is_argument_invalid(
    step: AgentStep,
) -> bool:
    return step.error in ARGUMENT_ERRORS

    

def count_argument_validity(
    steps: list[AgentStep],
) -> tuple[int, int]:

    valid_calls = 0
    total_calls = 0

    for step in steps:

        if step.error == "unknown_tool":
            continue

        total_calls += 1

        if not is_argument_invalid(step):
            valid_calls += 1

    return valid_calls, total_calls


def argument_validity(
    valid_calls: int,
    total_calls: int,
) -> float:

    if total_calls == 0:
        return 1.0

    return valid_calls / total_calls


def average_agent_steps(results: list[dict]) -> float:

    if not results:
        return 0.0

    return sum(
        len(result["agent_result"].steps)
        for result in results
    ) / len(results)


def average_tool_calls(results: list[dict]) -> float:

    if not results:
        return 0.0

    return sum(
        result["agent_result"].total_tool_calls
        for result in results
    ) / len(results)


def max_step_failure_rate(
    results: list[dict],
) -> float:

    if not results:
        return 0.0

    failures = sum(
        1
        for result in results
        if result.get("error")
        == "max_agent_steps_exceeded"
    )

    return failures / len(results)


def reference_answer_match(
    expected_answer: str | None,
    actual_answer: str,
) -> bool | None:

    if expected_answer is None:
        return None

    return (
        expected_answer.lower()
        in actual_answer.lower()
    )


def latency_percentiles(
    latencies: list[float],
) -> tuple[float, float]:

    if not latencies:
        return 0.0, 0.0

    p50 = float(
        np.percentile(latencies, 50)
    )

    p95 = float(
        np.percentile(latencies, 95)
    )

    return p50, p95