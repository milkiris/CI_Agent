# services/investigation_service.py
# 把原始资料变成调查资料, 没有 LLM 推理。 日志解析和 diff 匹配都是程序规则。
from models.github import FailureContext
from models.failure import FailureSignal
from models.evidence import InvestigationContext

from parsers.pytest_parser import PytestLogParser
from matching.diff_matcher import DiffMatcher


class InvestigationService:

    def __init__(
        self,
        parser: PytestLogParser | None = None,
        matcher: DiffMatcher | None = None,
    ):
        self.parser = parser or PytestLogParser()
        self.matcher = matcher or DiffMatcher()

    def build(
        self,
        failure_context: FailureContext,
    ) -> InvestigationContext:

        signals: list[FailureSignal] = []

        # Parse each failed job's logs independently.
        for log in failure_context.logs:

            job_signals = self.parser.parse(
                job_id=log.job_id,
                content=log.content,
                truncated=log.truncated,
            )

            signals.extend(job_signals)

        # Associate signals with changed code.
        matches = self.matcher.match(
            signals=signals,
            diff=failure_context.commit_diff,
        )

        matched_ids = {
            match.signal_id
            for match in matches
        }

        unmatched_ids = [
            signal.signal_id
            for signal in signals
            if signal.signal_id not in matched_ids
        ]

        return InvestigationContext(
            failure_context=failure_context,
            failure_signals=signals,
            evidence_matches=matches,
            unmatched_signal_ids=unmatched_ids,
            diff_available=(
                failure_context.commit_diff is not None
            ),
        )
