# models/disgnosis_state.py
from typing import Literal
import json

from pydantic import BaseModel, Field
from errors.agent import ToolCallBlockedError


class DiagnosisState(BaseModel):
    run_id: int

    status: Literal[        # 限制 Agent 的执行状态
        "investigating",    # Agent 正在调查
        "completed",        # 调查完成
        "abstained",        # 证据不足，放弃给出确定诊断
        "failed",           # 调查过程出现无法恢复的错误
    ] = "investigating"

    evidence_ids: list[str] = Field(       # 证据 ID 列表，默认值是一个空列表。
        default_factory=list
    )

    tool_calls: int = Field(default=0, ge=0)
    max_tool_calls: int = Field(default=5, gt=0)     # 本次调查最多发起多少次工具调用。

    visited_actions: set[str] = Field(      # 防止相同工具和参数被反复调用。
        default_factory=set
    )

    missing_evidence: list[str] = Field(
        default_factory=list
    )

    stop_reason: str | None = None
    
    steps: int = Field(default=0, ge=0)
    max_steps: int = Field(default=5, gt=0)

    tool_errors: list[str] = Field(
        default_factory=list
    )

    def make_action_key(
        self,
        tool_name: str,
        arguments: dict,
    ) -> str:
        """Create a stable key for tool + arguments.生成稳定的工具调用标识"""

        canonical_args = json.dumps(
            arguments,
            sort_keys=True,  # 按键名排序，让参数顺序不影响结果
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return f"{tool_name}:{canonical_args}"

    def can_call_tool(
        self,
        tool_name: str,
        arguments: dict,
    ) -> bool:
        if self.status != "investigating":
            return False

        if self.tool_calls >= self.max_tool_calls:
            return False

        key = self.make_action_key(tool_name, arguments)
        return key not in self.visited_actions


    def record_tool_call(
        self,
        tool_name: str,
        arguments: dict,
    ) -> None:
        # TODO:
        # 修改现有 record_tool_call()，使它记录工具调用尝试，但让真正的 Retry 策略由底层 Client 和统一执行器管理。
        if self.status != "investigating":
            raise ToolCallBlockedError(
                "Diagnosis is not investigating"
            )

        if self.tool_calls >= self.max_tool_calls:
            raise ToolCallBlockedError(
                "Tool call budget exceeded"
            )

        key = self.make_action_key(tool_name, arguments)

        if key in self.visited_actions:
            raise ToolCallBlockedError(
                "Duplicate tool call"
            )

        self.visited_actions.add(key)
        self.tool_calls += 1

    def add_evidence(self, evidence_id: str) -> None:
        if evidence_id not in self.evidence_ids:
            self.evidence_ids.append(evidence_id)

    def mark_missing(self, reason: str) -> None:
        if reason not in self.missing_evidence:
            self.missing_evidence.append(reason)
