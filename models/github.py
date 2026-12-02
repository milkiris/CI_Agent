
from pydantic import BaseModel, ConfigDict, Field


class GitHubModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class WorkflowRun(GitHubModel):
    id: int
    name: str | None = None
    event: str
    status: str
    conclusion: str | None = None   # status / conclusion 使用普通 str，后续考虑使用 Literal 或 Enum
    head_sha: str
    run_attempt: int = 1


class WorkflowStep(GitHubModel):
    name: str
    number: int
    status: str
    conclusion: str | None = None


class WorkflowJob(GitHubModel):
    id: int
    run_id: int
    name: str
    status: str
    conclusion: str | None = None
    steps: list[WorkflowStep] = Field(
        default_factory=list
    )


class JobLogs(GitHubModel):
    # 日志
    job_id: int
    content: str
    truncated: bool = False


class ChangedFile(GitHubModel):
    filename: str
    status: str
    additions: int = 0
    deletions: int = 0
    patch: str | None = None    # 代码变更内容


class CommitDiff(GitHubModel):
    # # 仅定义了 base_sha、head_sha，可以明确比较策略，例如 PR base 与 head，或适当的提交区间
    base_sha: str      # Commit SHA（提交哈希值）， 作为比较基准的代码版本（起点）
    head_sha: str      # Commit SHA（提交哈希值），你想检查的代码版本（终点）。
    files: list[ChangedFile] = Field(
        default_factory=list
    )
    additions: int = 0
    deletions: int = 0


class FailureContext(GitHubModel): 
    # 从 GitHub 获取的一次 CI 失败资料包
    workflow: WorkflowRun
    failed_jobs: list[WorkflowJob] 
    logs: list[JobLogs]
    commit_diff: CommitDiff | None = None   
