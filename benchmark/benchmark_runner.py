"""Offline CI inputs; only the configured model service uses the network."""
import argparse
import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from pydantic import BaseModel, Field
from benchmark.dataset import DEFAULT_ROOT, load_case, load_manifest
from benchmark.schemas import BenchmarkCase
from providers.fixture import FixtureCIDataProvider
from services.provider_diagnosis import diagnose_with_provider


class BenchmarkResult(BaseModel):
    case_id: str
    status: str = 'failed'
    prediction: dict | None = None
    source_evidence: dict[str, dict] = Field(default_factory=dict)
    latency_ms: float = 0
    tool_calls: int = 0
    tool_trajectory: list[dict] = Field(default_factory=list)
    trace: dict | None = None
    error: str | None = None
    dataset_version: str | None = None
    model_name: str | None = None
    prompt_version: str
    timestamp: str
    attempt: int
    experiment_id: str
    run_seed: int | None = None  # Current LLM adapter does not support a seed.


class BenchmarkRunner:
    def __init__(self, root=DEFAULT_ROOT, *, llm_factory=None, attempt=1):
        if attempt < 1:
            raise ValueError('attempt must be positive')
        self.root, self.attempt = Path(root), attempt
        if llm_factory is None:
            from generation.llm import LLMService
            llm_factory = LLMService
        self.llm_factory = llm_factory

    async def run_case(self, case: BenchmarkCase | str) -> BenchmarkResult:
        from agents.prompts import DIAGNOSIS_SYSTEM_PROMPT
        from models.diagnosis import FinalDecision
        case_id = case if isinstance(case, str) else case.case_id
        result = BenchmarkResult(case_id=case_id, attempt=self.attempt,
            experiment_id=str(uuid4()), timestamp=datetime.now(timezone.utc).isoformat(),
            prompt_version=hashlib.sha256((DIAGNOSIS_SYSTEM_PROMPT
                + "\nFinal response JSON Schema:\n"
                + json.dumps(FinalDecision.model_json_schema(), ensure_ascii=False)).encode()).hexdigest())
        start, llm = perf_counter(), None
        try:
            bound = load_case(case_id, self.root)
            if not isinstance(case, str) and case != bound:
                raise ValueError('Case differs from registered dataset')
            provider = FixtureCIDataProvider(self.root / 'cases' / case_id / 'fixtures')
            result.dataset_version = hashlib.sha256(bound.model_dump_json().encode()).hexdigest()
            llm = self.llm_factory()
            result.model_name = llm.model
            source = provider.source
            execution = await diagnose_with_provider(provider, source.owner, source.repo,
                source.run_id, base_sha=source.base_sha, llm=llm)
            result.source_evidence = execution.source_evidence
            result.prediction = execution.report.model_dump(mode='json')
            result.trace = execution.trace.model_dump(mode='json')
            result.status = execution.report.status
            result.error = execution.report.error
            result.tool_calls = execution.trace.tool_calls
            result.tool_trajectory = result.trace['tool_steps']
        except Exception as exc:
            result.error = type(exc).__name__
        finally:
            if llm is not None and getattr(llm, 'client', None) is not None:
                try:
                    await llm.client.close()
                except Exception:
                    pass
            result.latency_ms = (perf_counter() - start) * 1000
        return result

    async def run_suite(self, cases):
        return [await self.run_case(case) for case in cases]


def persist(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + str(uuid4()) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


async def main():
    from dotenv import load_dotenv
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--case-id')
    group.add_argument('--suite', choices=['core'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--score-output', type=Path)
    parser.add_argument('--allow-pending', action='store_true')
    args = parser.parse_args()
    if args.score_output:
        from benchmark.validate_dataset import validate_dataset
        errors = validate_dataset(args.root, allow_pending=args.allow_pending)
        if errors:
            parser.error('\n'.join(errors))
        if args.score_output.exists() or args.score_output.resolve() == args.output.resolve():
            parser.error('Score output must be a new, distinct file')
    if args.output.exists():
        parser.error('Output exists; choose a new output file for each experiment')
    load_dotenv()
    runner = BenchmarkRunner(args.root, attempt=args.attempt)
    cases = [args.case_id] if args.case_id else [c.case_id for c in load_manifest(args.root).cases]
    results = []
    for case in cases:
        result = await runner.run_case(case)
        results.append(result.model_dump(mode='json'))
        persist(args.output, results[0] if args.case_id else results)
        print(f'{case}: {result.status}')
    if args.score_output:
        from benchmark.scorer import evaluate
        persist(args.score_output, evaluate(results, args.root, allow_pending=args.allow_pending))
    return int(any(r['status'] == 'failed' for r in results))


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
