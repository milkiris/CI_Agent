from agents.state import AgentStep
from pydantic import BaseModel, Field
from models.diagnosis_report import DiagnosisReport
from models.validation import ValidationResult


class DiagnosisTrace(BaseModel):
    # 本次诊断的运行统计和校验记录，由DiagnosisService创建或者更新
    run_id: int
    stop_reason: str | None = None
    raw_final_output: str | None = None
    final_output_errors: list[str] = Field(default_factory=list)
    tool_calls: int = 0
    steps: int = 0
    llm_iterations: int = 0
    tool_steps: list[AgentStep] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    validation: ValidationResult = Field(default_factory=lambda: ValidationResult(valid=False))


class DiagnosisExecution(BaseModel):
    # 将报告与运行记录放在一起的结果包，由DiagnosisService创建或者更新
    report: DiagnosisReport
    trace: DiagnosisTrace
    source_evidence: dict[str, dict] = Field(default_factory=dict)
