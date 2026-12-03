
# agents/diagnosis_agent.py

# 组织 CI 诊断、检查模型结论、生成草稿。
# 接收 InvestigationContext。
# 先创建 DiagnosisState，记录本次调查状态，再通过 ContextBuilder 做两件事：
# FailureSignal / EvidenceMatch
#     → 包装成 EvidenceRecord
#     → 存入 EvidenceStore
#     → 将证据 ID 登记到 DiagnosisState

import json
from pydantic import ValidationError

from core.agent_runtime import AgentRuntime
from agents.prompts import DIAGNOSIS_SYSTEM_PROMPT
from agents.context_builder import ContextBuilder
from agents.diagnosis_state import DiagnosisState
from models.diagnosis import DiagnosisDraft, FinalDecision, parse_final_decision
from models.diagnosis_status import DiagnosisDraftStatus
from models.evidence import InvestigationContext

from investigation.evidence_store import EvidenceStore
from investigation.evidence_reconciler import reconcile_evidence


class DiagnosisAgent:

    def __init__(
        self,
        runtime: AgentRuntime,
        store: EvidenceStore,
        context_builder: ContextBuilder,
    ):
        self.runtime = runtime
        self.runtime.system_prompt = (
            DIAGNOSIS_SYSTEM_PROMPT
            + "\nFinal response JSON Schema:\n"
            + json.dumps(FinalDecision.model_json_schema(), ensure_ascii=False)
        )
        self.runtime.duplicate_policy = "feedback"
        self.runtime.terminal_action_names = frozenset({"final", "abstain"})
        self.store = store
        self.context_builder = context_builder

    def _make_draft(
        self,
        state: DiagnosisState,
        status: DiagnosisDraftStatus,
        root_cause: str | None = None,
        evidence_ids: list[str] | None = None,
        decision: FinalDecision | None = None,
    ) -> DiagnosisDraft:

        return DiagnosisDraft(
            run_id=state.run_id,
            raw_final_output=state.raw_final_output,
            final_output_errors=state.final_output_errors,
            status=status,
            root_cause=root_cause,
            evidence_ids=evidence_ids or [],
            stop_reason=state.stop_reason,
            message=state.message,
            tool_calls=state.tool_calls,
            steps=state.steps,
            tool_steps=state.tool_steps,
            llm_iterations=state.llm_iterations,   # 将模型调用轮数写入诊断草稿；增加对“整个调查超时”的处理，让它成为明确的停止原因。
            missing_evidence=state.missing_evidence,
            **(decision.model_dump(include={"root_cause_category", "claims", "suggested_fix", "confidence"}) if decision else {}),
        )

    async def diagnose(
        self,
        investigation: InvestigationContext,
        *,
        conversation_id: str,
    ) -> DiagnosisDraft:

        # 1. Initialize state.
        state = DiagnosisState(
            run_id=investigation.failure_context.workflow.id,
        )

        # 2. Register initial Day 3-4 evidence.
        self.context_builder.register_initial_evidence(
            investigation,
            self.store,
            state,
        )

        initial_context = (
            self.context_builder.build_initial_context(
                investigation,
                self.store,
                state,
            )
        )

        # 3. Delegate the entire Agent Loop to Runtime.
        try:
            result = await self.runtime.run(
                conversation_id=conversation_id,
                user_message=initial_context,
            )
        except Exception as exc:
            reconcile_evidence(state, self.store)
            state.status = "failed"
            state.stop_reason = "runtime_exception"
            state.message = f"Runtime failed ({type(exc).__name__})"
            return self._make_draft(state, "failed")

        # 4. Synchronize execution results.
        state.tool_calls = result.total_tool_calls

        # AgentResult.steps contains execution records,
        # not necessarily the number of LLM iterations.
        state.tool_steps = [step.model_copy(deep=True) for step in result.steps]
        state.steps = len(result.steps)
        state.llm_iterations = result.total_llm_iterations
        for step in result.steps:
            if step.error:
                state.mark_missing(f"{step.tool_name}: {step.error}")

        # Restore any evidence already saved by tools.
        reconcile_evidence(state, self.store)

        # 5. Handle Runtime errors.
        if result.error:

            state.stop_reason = result.error
            state.message = result.answer

            if result.error in {
                "max_tool_calls_exceeded",
                "run_timeout",
                "max_agent_steps_exceeded",
                "duplicate_tool_call",
            }:
                state.status = "abstained"
                return self._make_draft(
                    state, "abstained"
                )

            state.status = "failed"
            return self._make_draft(
                state, "failed"
            )

        # 6. Parse structured final output. Preserve raw output for evaluator diagnostics.
        state.raw_final_output = result.answer
        try:
            decision = parse_final_decision(
                result.answer
            )

        except (ValidationError, ValueError) as exc:
            if isinstance(exc, ValidationError):
                state.final_output_errors = [
                    ".".join(str(part) for part in error["loc"]) + ": " + error["type"]
                    for error in exc.errors(include_input=False, include_url=False)
                ]
            else:
                state.final_output_errors = [str(exc)]
            state.status = "abstained"
            state.stop_reason = "invalid_final_output"

            return self._make_draft(
                state, "abstained"
            )

        # 7. Model explicitly abstains.
        if decision.action == "abstain":
            state.status = "abstained"
            state.stop_reason = "insufficient_evidence"
            state.message = decision.reason or "Insufficient evidence to diagnose"

            return self._make_draft(
                state, "abstained"
            )

        # 8. Validate evidence references.
        if not decision.root_cause or not (
            decision.root_cause.strip()
        ):
            state.status = "abstained"
            state.stop_reason = "missing_root_cause"

            return self._make_draft(
                state, "abstained"
            )

        if not decision.evidence_ids:
            state.status = "abstained"
            state.stop_reason = "missing_evidence"

            return self._make_draft(
                state, "abstained"
            )

        for evidence_id in decision.evidence_ids:

            if (
                self.store.get(evidence_id) is None
                or evidence_id not in state.evidence_ids
            ):
                state.status = "abstained"
                state.stop_reason = (
                    "invalid_evidence_reference"
                )

                return self._make_draft(
                    state, "abstained"
                )

        # 9. Produce a diagnosis draft.
        state.status = "proposed"
        state.stop_reason = "final_proposed"

        return self._make_draft(
            state,
            "proposed",
            root_cause=decision.root_cause,
            decision=decision,
            evidence_ids=list(
                dict.fromkeys(decision.evidence_ids)
            ),
        )
