
# models/evidence.py

from typing import Literal
from pydantic import BaseModel, Field

from models.github import FailureContext
from models.failure import FailureSignal


class EvidenceMatch(BaseModel):
    # 失败信号与代码变更位置的关联
    signal_id: str

    file_path: str
    line_number: int | None = None

    match_type: Literal[
        "exact_line",
        "same_file",
    ]
    patch_available: bool
    # 引用 Git Diff 中的原始证据
    evidence: str


class InvestigationContext(BaseModel):
    # 准备交给诊断流程的调查资料包
    # 原始资料 + 失败信号 + 代码匹配结果
    failure_context: FailureContext

    failure_signals: list[FailureSignal] = Field(
        default_factory=list
    )

    evidence_matches: list[EvidenceMatch] = Field(
        default_factory=list
    )

    unmatched_signal_ids: list[str] = Field(
        default_factory=list
    )

    diff_available: bool = False
