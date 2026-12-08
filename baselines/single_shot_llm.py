import json
from pydantic import ValidationError
from models.diagnosis_report import DiagnosisReport
from investigation.evidence_validator import EvidenceValidator
from evaluation.llm import EvaluationLLM

PROMPT = """You diagnose CI failures using only the supplied evidence. Do not request tools or invent evidence.
Return exactly one JSON object matching the supplied DiagnosisReport schema.
For status=abstained, set root_cause_category=unknown, provide abstain_reason, and leave root_cause,
suggested_fix, confidence, and claims empty. For status=diagnosed, provide a known category, nonempty
root_cause and evidence_ids. List only evidence IDs shown in the context. Leave claims as an empty list; explain the causal reasoning
in root_cause and cite the supporting evidence IDs. Do not copy inferred facts into structured claims.
If evidence is insufficient, abstain. One response only; no tool calls.
"""


class SingleShotLLMBaseline:
    def __init__(self, llm_factory=EvaluationLLM):
        self.llm_factory = llm_factory

    async def diagnose(self, case, context):
        llm = self.llm_factory(context)
        try:
            schema = DiagnosisReport.model_json_schema()
            messages = [
                {"role": "system", "content": PROMPT + "\nSchema:\n" + json.dumps(schema, ensure_ascii=False)},
                {"role": "user", "content": context.prompt},
            ]
            raw = await llm.generate_json(messages)
            context.trace["raw_output"] = raw
            # Evidence IDs are a closed set: reject hallucinated IDs before
            # scoring and retain exact diagnostics in the trial trace.
            visible_ids = {r.evidence_id for r in context.store.list_all()}
            submitted_ids = set(raw.get("evidence_ids", [])) if isinstance(raw, dict) else set()
            unknown_ids = sorted(submitted_ids - visible_ids)
            if unknown_ids:
                context.trace["validation_errors"] = [f"Unknown evidence IDs: {unknown_ids}"]
                raise ValueError(f"Unknown evidence IDs: {unknown_ids}")
            try:
                report = DiagnosisReport.model_validate(raw)
            except ValidationError as exc:
                context.trace["validation_errors"] = exc.errors(include_input=False, include_url=False)
                raise
            validation = EvidenceValidator().validate(report, context.store, expected_run_id=context.run_id,
                expected_head_sha=context.investigation.failure_context.workflow.head_sha)
            context.trace["evidence_validation"] = validation.model_dump(mode="json")
            if not validation.valid:
                raise ValueError("Invalid evidence references or claims: " + "; ".join(validation.errors))
            return report
        finally:
            await llm.close()
