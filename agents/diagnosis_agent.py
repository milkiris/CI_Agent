
# agents/diagnosis_agent.py


from pydantic import BaseModel, Field, ValidationError
from typing import Literal

from core.agent_runtime import AgentRuntime
from agents.prompts import DIAGNOSIS_SYSTEM_PROMPT
from agents.context_builder import ContextBuilder
from agents.diagnosis_state import DiagnosisState
from models.diagnosis import DiagnosisDraft
from models.evidence import InvestigationContext

from investigation.evidence_store import EvidenceStore
from investigation.evidence_reconciler import reconcile_evidence


class FinalDecision(BaseModel):
    """Structured LLM final response."""

    action: Literal["final", "abstain"]
    root_cause: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str | None = None


class DiagnosisAgent:

    def __init__(
        self,
        runtime: AgentRuntime,
        store: EvidenceStore,
        context_builder: ContextBuilder,
    ):
        self.runtime = runtime
        self.runtime.system_prompt = DIAGNOSIS_SYSTEM_PROMPT
        self.runtime.duplicate_policy = "feedback"
        self.store = store
        self.context_builder = context_builder

    def _make_draft(
        self,
        state: DiagnosisState,
        status: Literal["proposed", "abstained", "failed"],
        root_cause: str | None = None,
        evidence_ids: list[str] | None = None,
    ) -> DiagnosisDraft:

        return DiagnosisDraft(
            run_id=state.run_id,
            status=status,
            root_cause=root_cause,
            evidence_ids=evidence_ids or [],
            stop_reason=state.stop_reason,
            message=state.message,
            tool_calls=state.tool_calls,
            steps=state.steps,
            llm_iterations=state.llm_iterations,
            missing_evidence=state.missing_evidence,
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

        # 6. Parse structured final output.
        try:
            decision = FinalDecision.model_validate_json(
                result.answer
            )

        except ValidationError:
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
        state.status = "completed"
        state.stop_reason = "final_proposed"

        return self._make_draft(
            state,
            "proposed",
            root_cause=decision.root_cause,
            evidence_ids=list(
                dict.fromkeys(decision.evidence_ids)
            ),
        )
