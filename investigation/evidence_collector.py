# investigation/evidence_collector.py
# 调用已有 CIDataProvider，从 GitHub 获取更多证据，然后将数据转换为 EvidenceRecord 并存入 EvidenceStore。


import json

from providers.base import CIDataProvider

from models.evidence_record import EvidenceRecord
from investigation.evidence_store import EvidenceStore
from errors.evidence import InvestigationScopeError, EvidenceIntegrityError

class EvidenceCollector:

    def __init__(
        self,
        provider: CIDataProvider,
        store: EvidenceStore,
        owner: str,
        repo: str,
        run_id: int,
        run_attempt: int,
        allowed_job_ids: set[int],
        allowed_diff: tuple[str, str] | None = None,
        head_sha: str | None = None,
    ):
        self.head_sha = head_sha
        self.provider = provider
        self.store = store

        self.owner = owner
        self.repo = repo
        self.run_id = run_id
        self.run_attempt = run_attempt

        self.allowed_job_ids = set(allowed_job_ids)
        self.allowed_diff = allowed_diff

    def _save(
        self,
        source_type: str,
        source_ref: str,
        content: str,
        truncated: bool = False,
    ) -> EvidenceRecord:

        evidence = EvidenceRecord.create(
            run_id=self.run_id,
            head_sha=self.head_sha,
            source_type=source_type,
            source_ref=source_ref,
            content=content,
            truncated=truncated,
        )

        return self.store.add(evidence)

    async def collect_workflow(
        self,
    ) -> list[EvidenceRecord]:

        workflow = await self.provider.get_workflow_run(
            self.owner,
            self.repo,
            self.run_id,
        )

        if workflow.id != self.run_id:
            raise EvidenceIntegrityError("Workflow ID mismatch")

        if self.head_sha is not None and workflow.head_sha != self.head_sha:
            raise EvidenceIntegrityError("Workflow commit mismatch")

        content = workflow.model_dump_json()

        record = self._save(
            source_type="workflow",
            source_ref=(
                f"{self.owner}/{self.repo}/"
                f"runs/{workflow.id}"
            ),
            content=content,
        )

        return [record]

    async def collect_workflow_jobs(
        self,
    ) -> list[EvidenceRecord]:

        jobs = await self.provider.list_workflow_jobs(
            self.owner,
            self.repo,
            self.run_id,
            run_attempt=self.run_attempt,
        )

        records = []

        for job in jobs:
            if job.run_id != self.run_id:
                raise EvidenceIntegrityError(
                    "Job belongs to another workflow"
                )

            # Jobs returned by this run/attempt
            # become eligible for log investigation.
            self.allowed_job_ids.add(job.id)

            content = job.model_dump_json()

            record = self._save(
                source_type="job",
                source_ref=(
                    f"{self.owner}/{self.repo}/"
                    f"runs/{self.run_id}/"
                    f"attempts/{self.run_attempt}/"
                    f"jobs/{job.id}"
                ),
                content=content,
            )

            records.append(record)

        return records

    async def collect_job_logs(
        self,
        job_id: int,
    ) -> list[EvidenceRecord]:

        if job_id not in self.allowed_job_ids:
            raise InvestigationScopeError(
                "Job ID is outside investigation scope"
            )

        logs = await self.provider.get_job_logs(
            self.owner,
            self.repo,
            job_id,
        )

        if logs.job_id != job_id:
            raise EvidenceIntegrityError("Job log ID mismatch")

        record = self._save(
            source_type="job_log",
            source_ref=(
                f"{self.owner}/{self.repo}/"
                f"jobs/{job_id}/logs"
            ),
            content=logs.content,
            truncated=logs.truncated,
        )

        return [record]

    async def collect_commit_diff(
        self,
        base_sha: str,
        head_sha: str,
    ) -> list[EvidenceRecord]:

        if self.allowed_diff != (
            base_sha, head_sha
        ):
            raise InvestigationScopeError(
                "Commit range outside investigation scope"
            )

        diff = await self.provider.get_commit_diff(
            self.owner,
            self.repo,
            base_sha,
            head_sha,
        )

        if (
            diff.base_sha != base_sha
            or diff.head_sha != head_sha
        ):
            raise EvidenceIntegrityError(
                "Commit comparison mismatch"
            )

        # Limit the representation sent to the agent.
        # Full metadata remains available upstream.
        files = []

        for changed in diff.files:
            files.append({
                "filename": changed.filename,
                "status": changed.status,
                "additions": changed.additions,
                "deletions": changed.deletions,
                "patch": (
                    changed.patch[:4000]    # 不直接保存完整 Diff
                    if changed.patch
                    else None
                ),
            })

        content = json.dumps(
            {
                "base_sha": base_sha,
                "head_sha": head_sha,
                "files": files,
            },
            ensure_ascii=False,
        )

        record = self._save(
            source_type="git_diff",
            source_ref=(
                f"{self.owner}/{self.repo}/"
                f"compare/{base_sha}...{head_sha}"
            ),
            content=content,
            truncated=any(
                changed.patch is not None
                and len(changed.patch) > 4000
                for changed in diff.files
            ),
        )

        return [record]