# agents/errors.py
class AgentError(Exception):
    """Base exception for Agent execution."""


class ToolCallBlockedError(AgentError):
    """Tool call rejected by execution policy."""