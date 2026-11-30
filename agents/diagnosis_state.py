from agents.state import AgentStep
"""Diagnosis data; execution policy and counters are owned by AgentRuntime."""
# 保存本次诊断的数据和结果统计。
from models.diagnosis_status import InvestigationStatus
from pydantic import BaseModel, Field


class DiagnosisState(BaseModel):
    run_id: int
    status: InvestigationStatus = "investigating"
    evidence_ids: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    stop_reason: str | None = None
    message: str | None = None
    # Snapshots copied from the Runtime, never used to enforce execution limits.
    tool_calls: int = Field(default=0, ge=0)
    steps: int = Field(default=0, ge=0)  # Tool execution records, including rejected calls.
    llm_iterations: int = Field(default=0, ge=0)
    tool_steps: list[AgentStep] = Field(default_factory=list)

    def add_evidence(self, evidence_id: str) -> None:
        if evidence_id not in self.evidence_ids:
            self.evidence_ids.append(evidence_id)

    def mark_missing(self, reason: str) -> None:
        if reason not in self.missing_evidence:
            self.missing_evidence.append(reason)
