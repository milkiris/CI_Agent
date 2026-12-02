from agents.state import AgentStep
import json

# models/diagnosis.py
# 定义 LLM 决策模型和 DiagnosisDraft, LLM 的输出变得可验证。


# models/diagnosis.py

from typing import Literal

from pydantic import BaseModel, Field, ConfigDict
from models.diagnosis_report import RootCauseCategory, Confidence, EvidenceClaim
from models.diagnosis_status import DiagnosisDraftStatus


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
    # Agent 产生的诊断草稿，由DiagnosisAgent创建
    run_id: int

    status: DiagnosisDraftStatus

    root_cause: str | None = None

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    message: str | None = None
    raw_final_output: str | None = None
    final_output_errors: list[str] = Field(default_factory=list)
    root_cause_category: RootCauseCategory = "unknown"
    claims: list[EvidenceClaim] = Field(default_factory=list)
    suggested_fix: str | None = None
    confidence: Confidence | None = None
    stop_reason: str | None = None

    tool_calls: int = 0
    steps: int = 0
    llm_iterations: int = 0
    tool_steps: list[AgentStep] = Field(default_factory=list)

    missing_evidence: list[str] = Field(
        default_factory=list
    )



class FinalDecision(BaseModel):
    """LLM decision; report status is assigned by the application."""
    # 对模型最终回答的结构定义，解析模型回答时创建
    model_config = ConfigDict(extra="forbid")
    action: Literal["final", "abstain"]
    root_cause: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str | None = None
    root_cause_category: RootCauseCategory = "unknown"
    claims: list[EvidenceClaim] = Field(default_factory=list)
    suggested_fix: str | None = None
    confidence: Confidence | None = None


def parse_final_decision(answer: str) -> FinalDecision:
    """Accept one JSON decision, optionally surrounded by prose or fences.
    Never choose between multiple objects or salvage a nested decision.
    """
    decoder = json.JSONDecoder()
    objects = []
    offset = 0
    while offset < len(answer):
        start = answer.find("{", offset)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(answer, start)
        except json.JSONDecodeError as exc:
            raise ValueError("Malformed JSON in final answer") from exc
        objects.append(value)
        offset = end
    if len(objects) != 1:
        raise ValueError("Expected exactly one final decision object")
    return FinalDecision.model_validate(objects[0])
