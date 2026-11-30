from agents.state import AgentStep
from pydantic import BaseModel, Field
from models.diagnosis_report import DiagnosisReport
from models.validation import ValidationResult


class DiagnosisTrace(BaseModel):
    run_id: int
    stop_reason: str | None = None
    tool_calls: int = 0
    steps: int = 0
    llm_iterations: int = 0
    tool_steps: list[AgentStep] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    validation: ValidationResult = Field(default_factory=lambda: ValidationResult(valid=False))


class DiagnosisExecution(BaseModel):
    report: DiagnosisReport
    trace: DiagnosisTrace
