# agents/stop_policy.py
# StopPolicy 的职责是：根据当前状态判断是否还能继续调查，以及应该如何停止。

# agents/stop_policy.py

from typing import Literal
from dataclasses import dataclass

from agents.diagnosis_state import DiagnosisState


StopReason = Literal[
    "continue",
    "completed",
    "abstained",
    "max_steps",
    "max_tool_calls",
    "duplicate_action",
    "timeout",
    "tool_error",
]


@dataclass(frozen=True)
class StopDecision:
    should_stop: bool
    reason: StopReason
    message: str = ""


class StopPolicy:

    def check(
        self,
        state: DiagnosisState,
        *,
        elapsed_seconds: float = 0.0,
        max_seconds: float = 60.0,
    ) -> StopDecision:
        # check() 控制的是整个 Agent 调查：

        if state.status != "investigating":
            return StopDecision(
                True,
                (
                    "completed"
                    if state.status == "completed"
                    else "abstained"
                ),
                "Investigation is not active",
            )

        if elapsed_seconds >= max_seconds:
            return StopDecision(
                True,
                "timeout",
                "Diagnosis time budget exhausted",
            )

        if state.steps >= state.max_steps:
            return StopDecision(
                True,
                "max_steps",
                "LLM decision budget exhausted",
            )

        return StopDecision(
            False,
            "continue",
        )

    def check_tool(
        self,
        state: DiagnosisState,
        tool_name: str,
        arguments: dict,
    ) -> StopDecision:
        # check_tool() 控制的是一次具体工具调用：

        if state.tool_calls >= state.max_tool_calls:
            return StopDecision(
                True,
                "max_tool_calls",
                "Tool budget exhausted",
            )

        key = state.make_action_key(
            tool_name,
            arguments,
        )

        if key in state.visited_actions:
            return StopDecision(
                True,
                "duplicate_action",
                "Tool call already attempted",
            )

        return StopDecision(False, "continue")
