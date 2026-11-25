from typing import Any
from pydantic import BaseModel, Field


class AgentStep(BaseModel):
    # 某一步出了问题，Agent 可能继续恢复
    step_id: int
    tool_name: str
    arguments: dict[str, Any]
    observation: Any | None = None
    latency_ms: float | None = None
    error: str | None = None


class AgentState(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)
    tool_calls: int = 0
    llm_iterations: int = 0


class AgentResult(BaseModel):
    # 整个 Agent run 最终为什么失败/终止， Agent 已经结束
    answer: str
    steps: list[AgentStep]
    total_llm_iterations: int = 0
    total_tool_calls: int
    error: str | None = None