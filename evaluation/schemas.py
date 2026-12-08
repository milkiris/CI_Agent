from dataclasses import dataclass, field
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from models.evidence import InvestigationContext
from investigation.evidence_store import EvidenceStore


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_name: str = "ci_failure_core"
    dataset_version: str = "v1"
    split: str = "test"
    protocol: Literal["fixed_context", "agentic_investigation"] = "fixed_context"
    repetitions: int = Field(default=3, ge=1)
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    systems: list[Literal["rule", "single_shot", "ci_agent"]] = ["rule", "single_shot", "ci_agent"]
    model_name: str = "deepseek-v4-flash"
    temperature: float = Field(default=0, ge=0, le=2)
    max_steps: int = Field(default=5, ge=1)
    max_tool_calls: int = Field(default=5, ge=0)
    max_input_chars: int = Field(default=8000, ge=1000)
    output_directory: str = "reports"
    allow_pending: bool = False


@dataclass
class EvaluationContext:
    run_id: int
    investigation: InvestigationContext
    store: EvidenceStore
    prompt: str
    config: EvaluationConfig
    provider: object
    visible_log_text: dict[str, str] = field(default_factory=dict)
    trace: dict = field(default_factory=dict)
    llm_calls: int = 0
    usage: list[dict] = field(default_factory=list)
    prompt_version: str | None = None
