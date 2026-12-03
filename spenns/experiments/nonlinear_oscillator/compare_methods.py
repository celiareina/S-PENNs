"""Prepare, run, and report the five-method nonlinear oscillator comparison."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys

from spenns.uq.artifacts import write_json
from .evaluation.verify_run import source_hashes, validate_reference, verify_completed_run
from spenns.experiments.nonlinear_oscillator.config import ARTIFACT_ROOT, DATA_DIR, RESULTS_DIR, comparison_environment, get_config

METHODS = (
    ("spenns", "half_normal"),
    ("spenns", "uniform"),
    ("spenns", "exponential"),
    ("mc_dropout", None),
    ("deep_ensemble", None),
)


def method_plan() -> list[dict]:
    config = get_config()
    plans = []
    for method, distribution in METHODS:
        cfg = (
            config
            if distribution is None
            else replace(
                config,
                epinet=replace(config.epinet, epistemic_idx_distribution=distribution),
            )
        )
        tag = f"{method}_ntrain{config.base.num_train_trajectories}"
        if distribution is not None:
            tag += f"_{distribution}"
        command = [sys.executable, "-m", "spenns.experiments.nonlinear_oscillator.run", "--uq-method", method]
        if distribution is not None:
            command += ["--epistemic-idx-distribution", distribution]
        plans.append(
            {
                "method": method,
                "distribution": distribution,
                "run_tag": tag,
                "command": command,
                "config": asdict(cfg),
                "manifest": str(RESULTS_DIR / "60_train_traj" / method / f"{tag}_manifest.json"),
            }
        )
    return plans


def prepare() -> dict:
    config = get_config()
    reference = validate_reference(DATA_DIR, config.reference)
    preparation = json.loads((DATA_DIR / "preparation.json").read_text())
    if preparation["status"] != "complete" or preparation["dataset_sha256"] != reference["dataset_sha256"]:
        raise ValueError("Run python -m spenns.experiments.nonlinear_oscillator.data.generate_data --prepare first.")
    plans = method_plan()
    for plan in plans:
        manifest_path = Path(plan["manifest"])
        plan["status"] = "pending"
        if manifest_path.exists():
            manifest = verify_completed_run(
                manifest_path, dataset_sha256=reference["dataset_sha256"], config=plan["config"]
            )
            plan["status"] = manifest["status"]
    report = {
        "status": "prepared",
        "example": "nonlinear oscillator",
        "full_method_results_status": "complete" if all(p["status"] == "complete" for p in plans) else "pending",
        "automatic_continuation": False,
        "automatic_retry": False,
        "dataset_sha256": reference["dataset_sha256"],
        "source_sha256": source_hashes(),
        "seed": config.base.seed,
        "model_dtype": "float32",
        "gpu": 0,
        "methods": plans,
        "required_outputs": [
            "all 40 test trajectory RL2E",
            "50 calibration trajectories for CP-STD",
            "all raw realizations and checkpoint hashes",
            "95 percent marginal coverage",
            "full-trajectory energy score",
            "component CRPS",
            "training and inference timings",
            "representative trajectory comparisons",
            "test-error distributions",
            "separately labeled algebraic and physical-reference diagnostics",
        ],
        "diagnostic_scope": "The retained N-GENNs algebraic checks do not establish physical energy conservation.",
    }
    write_json(ARTIFACT_ROOT / "workflow.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run", "report"), default="prepare")
    args = parser.parse_args()
    plan = prepare()
    if args.stage == "run":
        env = comparison_environment()
        for method in plan["methods"]:
            if method["status"] != "complete":
                subprocess.run(method["command"], env=env, check=True)
        plan = prepare()
    if args.stage == "report":
        if plan["full_method_results_status"] != "complete":
            pending = [p["run_tag"] for p in plan["methods"] if p["status"] != "complete"]
            raise RuntimeError(f"Full comparison is incomplete: {pending}")
        subprocess.run([sys.executable, "-m", "spenns.experiments.nonlinear_oscillator.evaluation.scoring_rules"], check=True)
        subprocess.run(
            [sys.executable, "-m", "spenns.plot", "--experiment", "nonlinear_oscillator"], check=True
        )
    print(
        json.dumps(
            {"status": plan["status"], "methods": {p["run_tag"]: p["status"] for p in plan["methods"]}}, indent=2
        )
    )


if __name__ == "__main__":
    main()
