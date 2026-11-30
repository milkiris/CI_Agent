"""Errors raised by the language model service."""


class LLMError(Exception):
    """Base class for language model service errors."""


class LLMAuthenticationError(LLMError):
    """The model provider rejected the configured credentials."""


class LLMTimeoutError(LLMError):
    """The LLM request timed out after retries."""


class LLMUnavailableError(LLMError):
    """Rate limiting or server failure exhausted retries."""
