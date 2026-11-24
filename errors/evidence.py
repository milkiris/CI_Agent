# agents/evidence.py
class InvestigationError(Exception):
    """Base class for investigation errors."""


class InvestigationScopeError(InvestigationError):
    """Requested resource is outside the allowed scope."""


class EvidenceIntegrityError(InvestigationError):
    """Returned evidence does not match the request."""