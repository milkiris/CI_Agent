# models/errors.py

class ProviderError(Exception):
    """Base exception for all GitHub API errors."""


class ProviderTimeoutError(ProviderError):
    """
    """


class ProviderUnavailableError(ProviderError):
    """
    """

