# agents/context_builder.py
# 把 CI Agent 已经收集、解析好的证据，整理成一段简洁、有重点的文字，交给 LLM 阅读。
# 因为 LLM 不需要每次都阅读完整的 GitHub Logs、Git Diff 和所有 EvidenceRecord，所以需要 ContextBuilder 帮它筛选和组织信息。

import json

from models.evidence import InvestigationContext
from models.evidence_record import EvidenceRecord
from agents.diagnosis_state import DiagnosisState
from investigation.evidence_store import EvidenceStore


class ContextBuilder:

    def __init__(
        self,
        max_initial_chars: int = 8000,
        max_observation_chars: int = 3000,
    ):
        self.max_initial_chars = max_initial_chars
        self.max_observation_chars = max_observation_chars

    def register_initial_evidence(
        self,
        investigation: InvestigationContext,
        store: EvidenceStore,
        state: DiagnosisState,
    ) -> None:

        # Register parsed failure signals.
        for signal in investigation.failure_signals:

            record = EvidenceRecord.create(
                run_id=state.run_id,
                head_sha=investigation.failure_context.workflow.head_sha,
                source_type="failure_signal",
                source_ref=(
                    f"job/{signal.source_job_id}/"
                    f"signal/{signal.signal_id}"
                ),
                content=signal.model_dump_json(),
                truncated=signal.source_truncated,
            )

            saved = store.add(record)
            state.add_evidence(saved.evidence_id)

        # Register code correlation results.
        for match in investigation.evidence_matches:

            record = EvidenceRecord.create(
                run_id=state.run_id,
                head_sha=investigation.failure_context.workflow.head_sha,
                source_type="evidence_match",
                source_ref=(
                    f"signal/{match.signal_id}/"
                    f"file/{match.file_path}"
                ),
                content=match.model_dump_json(),
            )

            saved = store.add(record)
            state.add_evidence(saved.evidence_id)

    def _append_with_budget(
        self,
        lines: list[str],
        text: str,
        limit: int,
    ) -> bool:

        used = sum(len(x) + 1 for x in lines)

        if used + len(text) + 1 > limit:
            return False

        lines.append(text)
        return True

    def build_initial_context(
        self,
        investigation: InvestigationContext,
        store: EvidenceStore,
        state: DiagnosisState,
    ) -> str:

        lines = []

        workflow = investigation.failure_context.workflow

        header = (
            f"CI Run: {workflow.id}\n"
            f"Conclusion: {workflow.conclusion}\n"
            f"Attempt: {workflow.run_attempt}\n"
            f"Head SHA: {workflow.head_sha}\n"
            f"Diff available: "
            f"{investigation.diff_available}"
        )

        lines.append(header)

        # Create a lookup from signal ID to matching files.
        matches_by_signal = {}

        for match in investigation.evidence_matches:
            matches_by_signal.setdefault(
                match.signal_id, []
            ).append(match)

        # Priority 1: failures that have exact matches.
        ordered_signals = sorted(
            investigation.failure_signals,
            key=lambda signal: (
                0 if any(
                    m.match_type == "exact_line"
                    for m in matches_by_signal.get(
                        signal.signal_id, []
                    )
                ) else 1
            ),
        )

        for signal in ordered_signals:

            source_ref = (
                f"job/{signal.source_job_id}/"
                f"signal/{signal.signal_id}"
            )

            record = next(
                (
                    item for item in store.list_all()
                    if item.source_type == "failure_signal"
                    and item.source_ref == source_ref
                ),
                None,
            )

            if record is None:
                continue

            # Keep the structured summary compact.
            item = (
                f"\n[Failure]\n"
                f"Evidence ID: {record.evidence_id}\n"
                f"Test: {signal.test_nodeid}\n"
                f"Exception: {signal.exception_type}\n"
                f"Message: {(signal.message or '')[:500]}"
            )

            if not self._append_with_budget(
                lines,
                item,
                self.max_initial_chars,
            ):
                break

            # Include matching code locations.
            for match in sorted(
                matches_by_signal.get(
                    signal.signal_id, []
                ),
                key=lambda m: (
                    0 if m.match_type == "exact_line"
                    else 1
                ),
            ):

                match_ref = (
                    f"signal/{match.signal_id}/"
                    f"file/{match.file_path}"
                )

                match_record = next(
                    (
                        x for x in store.list_all()
                        if x.source_type == "evidence_match"
                        and x.source_ref == match_ref
                    ),
                    None,
                )

                if match_record is None:
                    continue

                detail = (
                    f"[Diff Match]\n"
                    f"Evidence ID: {match_record.evidence_id}\n"
                    f"File: {match.file_path}\n"
                    f"Line: {match.line_number}\n"
                    f"Type: {match.match_type}"
                )

                self._append_with_budget(
                    lines,
                    detail,
                    self.max_initial_chars,
                )

        return "\n".join(lines)

    def build_tool_observation(
        self,
        evidence: list[EvidenceRecord],
    ) -> str:
        # Agent 调用新工具后，把新获得的证据整理成给 LLM 的观察结果

        lines = []

        for record in evidence:
            # Keep the ID and source even when the
            # original content is too large.
            header = (
                f"Evidence ID: {record.evidence_id}\n"
                f"Source: {record.source_type}\n"
                f"Reference: {record.source_ref}\n"
                f"Truncated: {record.truncated}\n"
            )

            remaining = (
                self.max_observation_chars
                - sum(len(x) + 1 for x in lines)
                - len(header)
                - 50
            )

            if remaining <= 0:
                break

            content = record.content[:remaining]

            lines.append(
                header
                + "Content:\n"
                + content
            )

        return "\n\n".join(lines)

    def build(self, *, system_prompt: str, history: list[dict], current_user_message: str) -> list[dict]:
        return [
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": current_user_message},
        ]

    def truncate_tool_result(self, observation: dict) -> str:
        if "records" in observation:
            return self.build_tool_observation([
                EvidenceRecord.model_validate(record)
                for record in observation["records"]
            ])
        return json.dumps(observation, ensure_ascii=False)[:self.max_observation_chars]
