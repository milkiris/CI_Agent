import json
import re
from models.diagnosis_report import DiagnosisReport


class RuleBaseline:
    async def diagnose(self, case, context):
        context.prompt_version = "rule-v2"
        candidates = []
        for record in context.store.list_all():
            if record.truncated:
                continue
            if record.source_type == "job_log":
                text = context.visible_log_text.get(record.evidence_id, "")
            elif record.source_type == "failure_signal":
                signal = json.loads(record.content)
                text = (signal.get("exception_type") or "") + " " + (signal.get("message") or "")[:500]
            else:
                continue
            for priority, pattern, category, cause, fix in [
                (0, r"ModuleNotFoundError", "dependency_failure", "A required Python module is unavailable.", "Install the missing dependency in the CI environment."),
                (0, r"ERROR: (?:ResolutionImpossible|Cannot install .+conflicting dependencies)", "dependency_failure", "The dependency resolver found incompatible package requirements.", "Reconcile conflicting dependency version constraints and regenerate the lock file."),
                (1, r"(?i)(missing|required|not set).{0,60}environment variable|environment variable.{0,60}(missing|required|not set)", "configuration_failure", "A required environment variable is missing.", "Configure the required CI environment variable."),
                (2, r"(?i)requires python|unsupported python version|python version.{0,30}incompatible", "environment_failure", "The Python version is incompatible.", "Use a supported Python version."),
            ]:
                if re.search(pattern, text):
                    candidates.append((priority, record.evidence_id, category, cause, fix))
        if candidates:
            _, eid, category, cause, fix = min(candidates)
            return DiagnosisReport(run_id=context.run_id, status="diagnosed", root_cause_category=category,
                root_cause=cause, suggested_fix=fix, evidence_ids=[eid], confidence="medium")
        return DiagnosisReport(run_id=context.run_id, status="abstained",
            abstain_reason="Insufficient causal evidence; a diff location match or a single timeout is not proof of cause.")
