# eval/trajectory_eval.py
from dataclasses import dataclass
from collections import Counter
import json


@dataclass
class TrajectoryResult:
    expected_tools: list[str]
    actual_tools: list[str]

    exact_match: bool
    correct_order: bool

    unnecessary_calls: int
    duplicate_calls: int

def count_duplicate_tool_calls(steps) -> int:
    seen = set()
    duplicates = 0

    for step in steps:

        key = (
            step.tool_name,
            json.dumps(step.arguments, sort_keys=True, ensure_ascii=False),
        )

        if key in seen:
            duplicates += 1
        else:
            seen.add(key)

    return duplicates

def count_unnecessary_calls(
    expected_tools: list[str],
    actual_tools: list[str],
) -> int:

    expected_counts = Counter(expected_tools)
    actual_counts = Counter(actual_tools)

    unnecessary = 0

    for tool_name, actual_count in actual_counts.items():

        expected_count = expected_counts.get(
            tool_name,
            0,
        )

        unnecessary += max(
            0,
            actual_count - expected_count,
        )

    return unnecessary

def is_correct_order(
    expected_tools: list[str],
    actual_tools: list[str],
) -> bool:

    if not expected_tools:
        return len(actual_tools) == 0

    expected_index = 0

    for tool in actual_tools:
        if (
            expected_index < len(expected_tools)
            and tool == expected_tools[expected_index]
        ):
            expected_index += 1

    return expected_index == len(expected_tools)


def evaluate_trajectory(
    expected_tools: list[str],
    steps,
) -> TrajectoryResult:

    actual_tools = [
        step.tool_name
        for step in steps
    ]

    exact_match = (
        actual_tools == expected_tools
    )

    correct_order = is_correct_order(
        expected_tools,
        actual_tools,
    )

    duplicate_calls = count_duplicate_tool_calls(
        steps
    )

    unnecessary_calls = count_unnecessary_calls(
        expected_tools,
        actual_tools,
    )

    return TrajectoryResult(
        expected_tools=expected_tools,
        actual_tools=actual_tools,
        exact_match=exact_match,
        correct_order=correct_order,
        unnecessary_calls=unnecessary_calls,
        duplicate_calls=duplicate_calls,
    )