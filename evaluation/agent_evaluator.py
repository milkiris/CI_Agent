import asyncio
import hashlib
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from pydantic import ValidationError
from benchmark.dataset import DEFAULT_ROOT, load_case, load_ground_truth
from benchmark.benchmark_runner import persist
from benchmark.scorer import BenchmarkScorer
from evaluation.context import build_context


class AgentEvaluator:
    def __init__(self, root=DEFAULT_ROOT):
        self.root = Path(root)

    async def evaluate(self, systems, cases, config):
        if not config.systems or len(set(config.systems)) != len(config.systems):
            raise ValueError("Select unique systems")
        if any(name not in systems for name in config.systems):
            raise ValueError("System is not registered")
        case_ids = [c if isinstance(c, str) else c.case_id for c in cases]
        # Validate selected fixtures before any paid inference.
        from benchmark.validate_dataset import validate_dataset
        errors = validate_dataset(self.root, allow_pending=config.allow_pending, case_ids=case_ids)
        if errors:
            raise ValueError("\n".join(errors))
        cases = [load_case(case_id, self.root) for case_id in case_ids]
        output = Path(config.output_directory) / str(uuid4()) / "comparison.json"
        summary = {"config": config.model_dump(), "trials": []}
        persist(output, summary)
        scorer = BenchmarkScorer(self.root)
        for case in cases:
            for repetition in range(1, config.repetitions + 1):
                for name in config.systems:
                    context = None
                    trial = dict(case_id=case.case_id, system=name, repetition=repetition,
                        order=len(summary["trials"]), dataset_hash=hashlib.sha256(case.model_dump_json().encode()).hexdigest(),
                        status="failed", prediction=None, error=None)
                    start = perf_counter()
                    try:
                        context = build_context(case, self.root, config)
                        report = await asyncio.wait_for(systems[name].diagnose(case, context), config.timeout_seconds)
                        trial.update(status=report.status, prediction=report.model_dump(mode="json"))
                    except TimeoutError:
                        trial["error"] = "timeout"
                    except (ValidationError, ValueError) as exc:
                        trial["error"] = "invalid_output: " + type(exc).__name__
                    except Exception as exc:
                        trial["error"] = type(exc).__name__
                    trial["latency_ms"] = (perf_counter() - start) * 1000
                    trial["source_evidence"] = {r.evidence_id: r.model_dump(mode="json") for r in context.store.list_all()} if context else {}
                    trial["input_prompt"] = context.prompt if context else None
                    trial["trace"] = context.trace if context else {}
                    trial["llm_calls"] = context.llm_calls if context else 0
                    trial["usage"] = context.usage if context else []
                    trial["prompt_version"] = context.prompt_version if context else None
                    trial["tool_calls"] = trial["trace"].get("tool_calls", 0)
                    # Truth is read only after execution; never passed to a system.
                    truth = next(t for t in load_ground_truth(self.root).cases if t.case_id == case.case_id)
                    trial["truth_status"] = truth.status
                    score = scorer.score(trial["prediction"], truth, trial["source_evidence"])
                    score.latency_ms, score.tool_calls = trial["latency_ms"], trial["tool_calls"]
                    trial["score"] = score.model_dump(mode="json")
                    summary["trials"].append(trial)
                    persist(output, summary)
        return {**summary, "output_path": str(output)}
