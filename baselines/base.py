from typing import Protocol
from benchmark.schemas import BenchmarkCase
from evaluation.schemas import EvaluationContext
from models.diagnosis_report import DiagnosisReport


class DiagnosticSystem(Protocol):
    async def diagnose(self, case: BenchmarkCase, context: EvaluationContext) -> DiagnosisReport: ...
