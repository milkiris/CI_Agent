"""Status contracts for investigation, draft, and report stages.

proposed: the agent produced a hypothesis; report validation is still pending.
diagnosed: the report contains a diagnosis; this is not proof of causality.
Creating a report model alone does not perform evidence validation.
"""
from typing import Literal, TypeAlias


UnsuccessfulDiagnosisStatus: TypeAlias = Literal["abstained", "failed"]
DiagnosisDraftStatus: TypeAlias = Literal["proposed"] | UnsuccessfulDiagnosisStatus
InvestigationStatus: TypeAlias = Literal["investigating"] | DiagnosisDraftStatus
DiagnosisStatus: TypeAlias = Literal["diagnosed"] | UnsuccessfulDiagnosisStatus
