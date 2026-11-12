# agent/exceptions.py

class AgentExecutionError(Exception):
    """Base exception for controlled agent execution failures."""


class AgentExecutionLimitError(AgentExecutionError):
    """Raised when the agent exceeds an execution limit."""


class ProviderTimeoutError(AgentExecutionError):
    """Raised when the LLM provider repeatedly times out."""


class ProviderUnavailableError(AgentExecutionError):
    """Raised when the LLM provider remains unavailable after retries."""

