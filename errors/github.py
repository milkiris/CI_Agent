"""Failures reported by the GitHub client."""

class GitHubError(Exception):
    """Base exception for all GitHub API errors."""


class GitHubAuthError(GitHubError):
    """Authentication failed (HTTP 401).

    The GitHub token may be missing, invalid, or expired.
    Do not retry without updating credentials.
    """


class GitHubPermissionError(GitHubError):
    """Permission denied (HTTP 403).

    The token may lack required repository permissions.
    Do not retry with the same credentials.
    """


class GitHubNotFoundError(GitHubError):
    """Resource not found or inaccessible (HTTP 404).

    Verify the repository, workflow run ID, or job ID.
    """


class GitHubRateLimitError(GitHubError):
    """GitHub API rate limit exceeded (HTTP 403/429).

    Retry only after the rate limit allows new requests.
    """


class GitHubServerError(GitHubError):
    """GitHub server error (HTTP 5xx).

    Usually transient; bounded retries may be appropriate.
    """


class GitHubTimeoutError(GitHubError):
    """GitHub API request timed out.

    Retry may be appropriate for idempotent operations.
    """


class GitHubResponseError(GitHubError):
    """Unexpected or malformed GitHub API response.

    Includes invalid JSON, unexpected HTTP responses,
    and other response-processing failures.
    """

class GitHubTransportError(GitHubError):
    """Connection, DNS or network transport failed; no valid response available."""
