# tools/ci_tools.py

from typing import Callable, Awaitable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from errors.github import (
    GitHubError, GitHubAuthError, GitHubPermissionError, GitHubNotFoundError,
    GitHubRateLimitError, GitHubServerError, GitHubTimeoutError,
    GitHubResponseError, GitHubTransportError,
)

# Stable, sanitized observations; never forward raw provider URLs or credentials.
GITHUB_TOOL_ERRORS = {
    GitHubAuthError: ("github_auth_error", "GitHub authentication failed"),
    GitHubPermissionError: ("github_permission_error", "GitHub permission denied"),
    GitHubNotFoundError: ("github_not_found", "GitHub resource not found"),
    GitHubRateLimitError: ("github_rate_limit", "GitHub rate limit reached"),
    GitHubServerError: ("github_server_error", "GitHub server unavailable"),
    GitHubTimeoutError: ("github_timeout", "GitHub request timed out"),
    GitHubTransportError: ("github_transport_error", "GitHub network transport failed"),
    GitHubResponseError: ("github_response_error", "Invalid GitHub response"),
}

from tools.base import BaseTool, ToolExecutionError

from models.evidence_record import EvidenceRecord
from investigation.evidence_collector import EvidenceCollector

from errors.evidence import (
    InvestigationScopeError,
    EvidenceIntegrityError,
)


# -------------------------
# 1. Argument Schemas
# -------------------------

class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetWorkflowRunArgs(StrictArgs):
    pass


class ListWorkflowJobsArgs(StrictArgs):
    pass


class GetJobLogsArgs(StrictArgs):
    job_id: int = Field(gt=0)


class GetCommitDiffArgs(StrictArgs):
    base_sha: str = Field(min_length=1)
    head_sha: str = Field(min_length=1)


# -------------------------
# 2. Result Schema
# -------------------------

class CIEvidenceOutput(BaseModel):
    evidence_ids: list[str]
    records: list[EvidenceRecord]


# -------------------------
# 3. Base Collector Tool
# -------------------------
class CollectorTool(BaseTool):

    result_schema = CIEvidenceOutput

    def __init__(
        self,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        handler: Callable[
            ...,
            Awaitable[list[EvidenceRecord]],
        ],
    ):
        self.name = name
        self.description = description
        self.args_schema = args_schema
        self.handler = handler
        # TODO:
        # 会把完整的 EvidenceRecord 返回给上层。
        # 这对于测试和内部程序调用没有问题。
        # 但如果上层 DiagnosisAgent 直接把整个输出序列化进 LLM 对话，可能导致：
        # - 一份 GitHub 日志占用大量 Token。
        # - 多次工具调用重复传入相同日志。
        # - Context Window 被大量无关日志填满。
        # 因此，你后续实现 Agent 时，可以区分内部工具结果和发送给 LLM 的 Observation。

        # 内部保留完整 records，但给 LLM 只传必要的 Evidence ID、摘要和精选日志片段。

    async def execute(
        self,
        arguments: BaseModel,
    ) -> CIEvidenceOutput:

        try:
            records = await self.handler(
                **arguments.model_dump()
            )

        except GitHubError as e:
            error_type, message = next(
                (value for cls, value in GITHUB_TOOL_ERRORS.items() if isinstance(e, cls)),
                ("github_error", "GitHub operation failed"),
            )
            raise ToolExecutionError(error_type=error_type, message=message) from e

        except InvestigationScopeError as e:
            raise ToolExecutionError(
                error_type="scope_error",
                message="Resource outside investigation scope",
            ) from e

        except EvidenceIntegrityError as e:
            raise ToolExecutionError(
                error_type="evidence_integrity_error",
                message="Evidence consistency check failed",
            ) from e

        return CIEvidenceOutput(
            evidence_ids=[
                record.evidence_id
                for record in records
            ],
            records=records,
        )

# -------------------------
# 4. Build CI Tools
# -------------------------

def build_ci_tools(
    collector: EvidenceCollector,
) -> list[BaseTool]:

    return [
        CollectorTool(
            name="get_workflow_run",
            description=(
                "Get metadata for the current CI workflow."
            ),
            args_schema=GetWorkflowRunArgs,
            handler=collector.collect_workflow,
        ),

        CollectorTool(
            name="list_workflow_jobs",
            description=(
                "List jobs in the current workflow attempt."
            ),
            args_schema=ListWorkflowJobsArgs,
            handler=collector.collect_workflow_jobs,
        ),

        CollectorTool(
            name="get_job_logs",
            description=(
                "Retrieve logs for an authorized CI job."
            ),
            args_schema=GetJobLogsArgs,
            handler=collector.collect_job_logs,     # 将 Collector 的方法绑定到工具。
        ),

        CollectorTool(
            name="get_commit_diff",
            description=(
                "Retrieve changes for the authorized "
                "commit comparison."
            ),
            args_schema=GetCommitDiffArgs,
            handler=collector.collect_commit_diff,
        ),
    ]