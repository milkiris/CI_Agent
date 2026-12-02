"""Case-bound, in-memory snapshot. No network or credential dependencies."""
from pathlib import Path
from benchmark.dataset import load_case, load_fixtures
from models.github import JobLogs


class FixtureError(ValueError):
    pass


class FixtureScopeError(FixtureError):
    pass


class FixtureMissingError(FixtureError):
    pass


class FixtureCIDataProvider:
    def __init__(self, fixture_dir):
        path = Path(fixture_dir).absolute()
        if path.name != 'fixtures' or path.parent.parent.name != 'cases':
            raise FixtureScopeError('Expected cases/<case_id>/fixtures')
        root, case_id = path.parent.parent.parent, path.parent.name
        if path.resolve() != path:
            raise FixtureScopeError('Symlinked fixture directory is not allowed')
        try:
            self.case = load_case(case_id, root)
            self._data = load_fixtures(case_id, root)
            source_case = load_case(self.case.derived_from, root) if self.case.derived_from else self.case
            self.source = source_case.source
        except OSError as exc:
            raise FixtureMissingError('Required fixture unavailable') from exc
        except ValueError as exc:
            raise FixtureError('Invalid frozen fixture') from exc

    def _scope(self, owner, repo, run_id=None):
        if (owner, repo) != (self.source.owner, self.source.repo) or (run_id is not None and run_id != self._data.workflow.id):
            raise FixtureScopeError('Request outside bound case')

    async def get_workflow_run(self, owner: str, repo: str, run_id: int):
        self._scope(owner, repo, run_id)
        return self._data.workflow.model_copy(deep=True)

    async def list_workflow_jobs(self, owner: str, repo: str, run_id: int, run_attempt: int | None = None):
        self._scope(owner, repo, run_id)
        if run_attempt is not None and run_attempt != self.case.run_attempt:
            raise FixtureScopeError('Historical attempt not frozen')
        return [j.model_copy(deep=True) for j in self._data.jobs]

    async def get_job_logs(self, owner: str, repo: str, job_id: int):
        self._scope(owner, repo)
        for span in self.case.logs:
            if span.job_id == job_id:
                lines = self._data.job_logs.splitlines(keepends=True)
                return JobLogs(job_id=job_id, content=''.join(lines[span.start_line-1:span.end_line]), truncated=span.truncated)
        raise FixtureMissingError('Job logs not frozen for bound case')

    async def get_commit_diff(self, owner: str, repo: str, base_sha: str, head_sha: str):
        self._scope(owner, repo)
        if (base_sha, head_sha) != (self._data.diff.base_sha, self._data.diff.head_sha):
            raise FixtureScopeError('Comparison outside bound case')
        return self._data.diff.model_copy(deep=True)
