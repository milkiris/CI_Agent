# models/diagnosis.py
# 定义 LLM 决策模型和 DiagnosisDraft, LLM 的输出变得可验证。


# models/diagnosis.py

from typing import Literal

from pydantic import BaseModel, Field


class AgentDecision(BaseModel):

    action: Literal[
        "tool", # 证据不足，需要获取新的 CI 信息。
        "final", # 已经形成一个有证据支撑的根因假设。
        "abstain", # 现有证据不足，无法可靠判断
    ]
    
    # action="tool" 时，tool_name 必须存在。
    # action="final" 时，必须有 root_cause。
    # action="abstain" 时，必须有 reason。

    tool_name: str | None = None

    arguments: dict = Field(
        default_factory=dict
    )

    root_cause: str | None = None

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    reason: str | None = None


class DiagnosisDraft(BaseModel):

    run_id: int

    status: Literal[
        "proposed",
        "abstained",
        "failed",
    ]

    root_cause: str | None = None

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    stop_reason: str | None = None
    message: str | None = None

    tool_calls: int = 0
    steps: int = 0
    llm_iterations: int = 0

    missing_evidence: list[str] = Field(
        default_factory=list
    )

