"""Fresh diagnosis context for any CIDataProvider; no GitHub client construction."""
from uuid import uuid4
from agents.diagnosis_agent import DiagnosisAgent

async def diagnose_with_provider(provider, owner, repo, run_id, *, base_sha=None, llm):
    from models.github import FailureContext
    from services.investigation_service import InvestigationService
    from investigation.evidence_store import EvidenceStore
    from investigation.evidence_collector import EvidenceCollector
    from agents.context_builder import ContextBuilder
    from core.agent_runtime import AgentRuntime
    from memory.conversation_store import ConversationStore
    from tools.ci_tools import build_ci_tools
    from tools.registry import ToolRegistry
    from services.diagnosis_service import diagnose_report
    workflow = await provider.get_workflow_run(owner, repo, run_id)
    if workflow.id != run_id:
        raise ValueError("Workflow ID mismatch")
    jobs = await provider.list_workflow_jobs(owner, repo, run_id, workflow.run_attempt)
    if any(job.run_id != run_id for job in jobs):
        raise ValueError("Job workflow mismatch")
    failed = [job for job in jobs if job.conclusion == "failure"]
    logs = [await provider.get_job_logs(owner, repo, job.id) for job in failed]
    if any(log.job_id != job.id for log, job in zip(logs, failed)):
        raise ValueError("Job log ID mismatch")
    diff = await provider.get_commit_diff(owner, repo, base_sha, workflow.head_sha) if base_sha else None
    if diff is not None and (diff.base_sha != base_sha or diff.head_sha != workflow.head_sha):
        raise ValueError("Commit comparison mismatch")
    investigation = InvestigationService().build(FailureContext(
        workflow=workflow, failed_jobs=failed, logs=logs, commit_diff=diff))
    store = EvidenceStore()
    collector = EvidenceCollector(
        provider=provider, store=store, owner=owner, repo=repo, run_id=run_id,
        run_attempt=workflow.run_attempt, allowed_job_ids={job.id for job in jobs},
        allowed_diff=(base_sha, workflow.head_sha) if base_sha else None,
        head_sha=workflow.head_sha,
    )
    builder = ContextBuilder()
    runtime = AgentRuntime(llm, ToolRegistry(build_ci_tools(collector)),
                           ConversationStore(), builder)
    agent = DiagnosisAgent(runtime=runtime, store=store, context_builder=builder)
    execution = await diagnose_report(agent, investigation, conversation_id=str(uuid4()))
    execution.source_evidence = {r.evidence_id: r.model_dump() for r in store.list_all()}
    return execution
