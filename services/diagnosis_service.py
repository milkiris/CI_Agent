# 把草稿变成经过检查的报告
import logging
from pydantic import ValidationError
from agents.diagnosis_agent import DiagnosisAgent
from models.evidence import InvestigationContext
from models.diagnosis_trace import DiagnosisExecution, DiagnosisTrace
from models.validation import ValidationResult
from investigation.evidence_validator import EvidenceValidator
from investigation.report_finalizer import build_report, finalize_report, abstain_report, failed_report


async def diagnose_report(agent: DiagnosisAgent, investigation: InvestigationContext, *, conversation_id: str) -> DiagnosisExecution:
    workflow = investigation.failure_context.workflow
    try:
        draft = await agent.diagnose(investigation, conversation_id=conversation_id)
    except Exception as exc:
        logging.getLogger(__name__).exception("Diagnosis failed before report generation")
        return DiagnosisExecution(
            report=failed_report(workflow.id, "diagnosis_exception"),
            trace=DiagnosisTrace(run_id=workflow.id, stop_reason="diagnosis_exception",
                                validation=ValidationResult(valid=False, errors=[type(exc).__name__])),
        )
    trace = DiagnosisTrace(run_id=workflow.id, stop_reason=draft.stop_reason,
                           raw_final_output=draft.raw_final_output,
                           final_output_errors=draft.final_output_errors,
                           tool_calls=draft.tool_calls, steps=draft.steps, tool_steps=draft.tool_steps,
                           llm_iterations=draft.llm_iterations, missing_evidence=draft.missing_evidence)
    try:
        candidate = build_report(draft)
    except ValidationError:
        trace.validation = ValidationResult(valid=False, errors=["Invalid report schema"])
        trace.stop_reason = "report_schema_invalid"
        return DiagnosisExecution(report=abstain_report(workflow.id, "Invalid report schema"), trace=trace)
    trace.validation = EvidenceValidator().validate(
        candidate, agent.store, expected_run_id=workflow.id, expected_head_sha=workflow.head_sha)
    if draft.stop_reason in {"invalid_evidence_reference", "invalid_final_output", "missing_root_cause", "missing_evidence"}:
        trace.validation = ValidationResult(valid=False, errors=[draft.stop_reason])
    report = finalize_report(candidate, trace.validation, expected_run_id=workflow.id,
                             system_error=candidate.error if candidate.status == "failed" else None)
    if not trace.validation.valid and report.status != "failed":
        trace.stop_reason = "evidence_validation_failed"
    return DiagnosisExecution(report=report, trace=trace)
