"""Run paired Day 11 trials against frozen fixtures."""
import argparse
import asyncio
import json
from pathlib import Path
from dotenv import load_dotenv
from benchmark.dataset import DEFAULT_ROOT, load_manifest
from baselines.rule_based import RuleBaseline
from baselines.single_shot_llm import SingleShotLLMBaseline
from evaluation.agent_adapter import DiagnosisAgentAdapter
from evaluation.agent_evaluator import AgentEvaluator
from evaluation.schemas import EvaluationConfig


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/eval_config.yaml"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--case-id", action="append")
    args = parser.parse_args()
    # JSON is a YAML subset, avoiding an extra YAML dependency.
    config = EvaluationConfig.model_validate(json.loads(args.config.read_text()))
    load_dotenv()
    systems = {"rule": RuleBaseline(), "single_shot": SingleShotLLMBaseline(), "ci_agent": DiagnosisAgentAdapter()}
    result = await AgentEvaluator(args.root).evaluate(systems,
        args.case_id or [c.case_id for c in load_manifest(args.root).cases], config)
    print(result["output_path"])
    return int(any(t["status"] == "failed" for t in result["trials"]))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
