from uuid import uuid4
from agents.context_builder import ContextBuilder
from agents.diagnosis_agent import DiagnosisAgent
from core.agent_runtime import AgentRuntime
from memory.conversation_store import ConversationStore
from tools.registry import ToolRegistry
from tools.ci_tools import build_ci_tools
from investigation.evidence_collector import EvidenceCollector
from services.diagnosis_service import diagnose_report
from evaluation.llm import EvaluationLLM


class FrozenContextBuilder(ContextBuilder):
    def __init__(self, prompt):
        super().__init__()
        self.prompt = prompt

    def register_initial_evidence(self, investigation, store, state):
        for record in store.list_all():
            state.add_evidence(record.evidence_id)

    def build_initial_context(self, investigation, store, state):
        return self.prompt


class DiagnosisAgentAdapter:
    def __init__(self, llm_factory=EvaluationLLM):
        self.llm_factory = llm_factory

    async def diagnose(self, case, context):
        config, provider = context.config, context.provider
        source = provider.source
        tools = []
        if config.protocol == "agentic_investigation":
            workflow = context.investigation.failure_context.workflow
            collector = EvidenceCollector(provider=provider, store=context.store, owner=source.owner,
                repo=source.repo, run_id=context.run_id, run_attempt=workflow.run_attempt,
                allowed_job_ids={j.id for j in await provider.list_workflow_jobs(source.owner, source.repo, context.run_id)},
                allowed_diff=(source.base_sha, workflow.head_sha), head_sha=workflow.head_sha)
            tools = build_ci_tools(collector)
        available_tools = [tool.name for tool in tools]
        llm = self.llm_factory(context)
        try:
            builder = FrozenContextBuilder(context.prompt)
            runtime = AgentRuntime(llm, ToolRegistry(tools), ConversationStore(), builder,
                max_iteration=config.max_steps, max_tool_calls=config.max_tool_calls if tools else 0,
                max_run_seconds=config.timeout_seconds)
            agent = DiagnosisAgent(runtime, context.store, builder)
            if config.protocol == "fixed_context":
                runtime.system_prompt += "\nNo investigation tools are available. Decide only from the supplied fixed evidence."
            execution = await diagnose_report(agent, context.investigation, conversation_id=str(uuid4()))
            context.trace = execution.trace.model_dump(mode="json")
            context.trace["available_tools"] = available_tools
            return execution.report
        finally:
            await llm.close()
