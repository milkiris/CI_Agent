from agents.context_builder import ContextBuilder
from agents.diagnosis_state import DiagnosisState
from benchmark.dataset import load_fixtures
from investigation.evidence_store import EvidenceStore
from models.evidence_record import EvidenceRecord
from models.github import FailureContext, JobLogs
from providers.fixture import FixtureCIDataProvider
from services.investigation_service import InvestigationService
from evaluation.schemas import EvaluationContext


def build_context(case, root, config):
    data = load_fixtures(case.case_id, root)
    logs = [JobLogs(job_id=s.job_id, content="\n".join(data.job_logs.splitlines()[s.start_line-1:s.end_line]), truncated=s.truncated) for s in case.logs]
    investigation = InvestigationService().build(FailureContext(workflow=data.workflow,
        failed_jobs=[j for j in data.jobs if j.conclusion == "failure"], logs=logs, commit_diff=data.diff))
    store = EvidenceStore()
    builder = ContextBuilder(max_initial_chars=config.max_input_chars)
    state = DiagnosisState(run_id=data.workflow.id)
    builder.register_initial_evidence(investigation, store, state)
    # Reserve half the shared budget for raw logs: collection/install errors
    # may never become parsed pytest signals. Keep full records for the scorer,
    # but expose only the identical rendered excerpt to every system.
    log_budget = config.max_input_chars // 2
    log_builder = ContextBuilder(max_observation_chars=log_budget // max(1, len(logs)))
    visible_log_text = {}
    log_blocks = []
    for log in logs:
        record = EvidenceRecord.create(source_type="job_log",
            source_ref=f"runs/{data.workflow.id}/jobs/{log.job_id}/logs",
            content=log.content, truncated=log.truncated,
            run_id=data.workflow.id, head_sha=data.workflow.head_sha)
        block = log_builder.build_tool_observation([record])
        if block:
            store.add(record)
            log_blocks.append(block)
            visible_log_text[record.evidence_id] = block.split("Content:\n", 1)[1]
    log_prompt = "\n\n".join(log_blocks)
    # Diff is part of the frozen shared evidence, not merely an authorization
    # hint for tools. Render each changed file and patch under the same budget.
    diff_lines = ["\n[Commit Diff]", f"Base SHA: {data.diff.base_sha}", f"Head SHA: {data.diff.head_sha}"]
    for changed in data.diff.files:
        diff_lines.append(f"\nFile: {changed.filename} ({changed.status}, +{changed.additions}/-{changed.deletions})")
        if changed.patch:
            diff_lines.append(changed.patch)
    diff_prompt = "\n".join(diff_lines)
    remaining = config.max_input_chars - len(log_prompt) - len(diff_prompt) - 4
    if remaining < 100:
        # Prioritize the failure logs and retain diff identity plus compact file summaries.
        diff_prompt = "\n[Commit Diff]\n" + "\n".join(f"{f.filename} ({f.status}, +{f.additions}/-{f.deletions})" for f in data.diff.files)
        remaining = config.max_input_chars - len(log_prompt) - len(diff_prompt) - 4
    builder.max_initial_chars = max(100, remaining)
    diff_record = EvidenceRecord.create(source_type="git_diff",
        source_ref=f"commits/{data.diff.base_sha}...{data.diff.head_sha}",
        content=diff_prompt, run_id=data.workflow.id, head_sha=data.workflow.head_sha)
    diff_prompt = diff_prompt.replace("[Commit Diff]", f"[Commit Diff]\nEvidence ID: {diff_record.evidence_id}", 1)
    diff_record.content = diff_prompt
    store.add(diff_record)
    prompt = builder.build_initial_context(investigation, store, state) + "\n\n" + log_prompt + "\n\n" + diff_prompt
    if len(prompt) > config.max_input_chars:
        raise ValueError("Fixed context header exceeds input budget")
    # All methods see exactly the IDs included by the shared input budget.
    visible = EvidenceStore()
    for record in store.list_all():
        if record.evidence_id in prompt:
            visible.add(record)
    return EvaluationContext(data.workflow.id, investigation, visible, prompt, config,
        FixtureCIDataProvider(root / "cases" / case.case_id / "fixtures"),
        visible_log_text=visible_log_text)
