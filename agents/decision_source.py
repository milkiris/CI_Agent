# agents/decision_source.py
# 最小决策接口，与CIDataProvider 思想相似。
# MockDecisionSource
    # → 用于 pytest，不调用真实 LLM

# EnterpriseRuntimeAdapter
    # → 使用真实 DeepSeek + Function Calling
from typing import Protocol

from models.diagnosis import AgentDecision

class DecisionSource(Protocol):

    async def next_decision(
        self,
        messages: list[dict],
        tool_names: list[str],
    ) -> AgentDecision:
        ...