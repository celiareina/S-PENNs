from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

from .config import (
    ARTIFACT_ROOT,
    DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    comparison_environment,
    enforce_gpu0_only_environment,
    get_config,
    verify_runtime,
)

enforce_gpu0_only_environment()

import numpy as np

from spenns.uq.checkpoints import RunCheckpoint

from spenns.uq.artifacts import (
    UQ_METHOD_DEEP_ENSEMBLE,
    UQ_METHOD_EPINET,
    UQ_METHOD_MC_DROPOUT,
    artifact_method_dir_name,
    build_artifact_stem,
    training_run_tag,
    normalize_uq_method,
    normalize_token,
)
from spenns.uq.artifacts import checksum, write_json
from .evaluation.verify_run import source_hashes, validate_reference, verify_completed_run, verify_samples
from spenns.experiments.nonlinear_oscillator.evaluation.physical_diagnostics import summarize as physical_diagnostics
from spenns.experiments.nonlinear_oscillator.data.trajectory import (
    DEFAULT_FIXED_TEST_COUNT,
    DEFAULT_FIXED_VAL_COUNT,
    TrajectoryDataset,
    load_raw_trajectories,
    split_indices_fixed_holdout,
)

from .evaluation.checkpoint import evaluate_method, evaluate_released, restore_run
from .training.fit import train_method


FIXED_CALIBRATION_COUNT = DEFAULT_FIXED_VAL_COUNT
FIXED_TEST_COUNT = DEFAULT_FIXED_TEST_COUNT


def _apply_overrides(config, args: argparse.Namespace):
    base_cfg = config.base
    ep_cfg = config.epinet
    ensemble_cfg = config.ensemble
    mc_cfg = config.mc_dropout
    benchmark_cfg = config.benchmark
    cp_std_cfg = config.cp_std
    reproducibility_cfg = config.reproducibility
    reference_cfg = config.reference

    seed = getattr(args, "seed", None)
    if seed is not None:
        seed = int(seed)
        base_cfg = replace(base_cfg, seed=seed)
        ep_cfg = replace(ep_cfg, seed=seed)
        reproducibility_cfg = replace(reproducibility_cfg, split_seed=seed)
        reference_cfg = replace(reference_cfg, seed=seed)

    base_seed = getattr(args, "base_seed", None)
    epinet_seed = getattr(args, "epinet_seed", None)
    split_seed = getattr(args, "split_seed", None)
    if base_seed is not None:
        base_cfg = replace(base_cfg, seed=int(base_seed))
    if epinet_seed is not None:
        ep_cfg = replace(ep_cfg, seed=int(epinet_seed))
    if split_seed is not None:
        reproducibility_cfg = replace(reproducibility_cfg, split_seed=int(split_seed))

    epistemic_idx_distribution = getattr(args, "epistemic_idx_distribution", None)
    if args.base_epochs is not None:
        base_cfg = replace(base_cfg, epochs=int(args.base_epochs))
    if args.epinet_epochs is not None:
        ep_cfg = replace(ep_cfg, epinet_epochs=int(args.epinet_epochs))
    if epistemic_idx_distribution is not None:
        ep_cfg = replace(
            ep_cfg,
            epistemic_idx_distribution=normalize_token(str(epistemic_idx_distribution)),
        )
    if args.ensemble_members is not None:
        ensemble_cfg = replace(ensemble_cfg, num_members=int(args.ensemble_members))
    if args.mc_dropout_rate is not None:
        mc_cfg = replace(mc_cfg, dropout_rate=float(args.mc_dropout_rate))
    if args.uq_num_samples is not None:
        benchmark_cfg = replace(benchmark_cfg, uq_num_samples=int(args.uq_num_samples))
    if args.cp_std_enabled:
        cp_std_cfg = replace(cp_std_cfg, enabled=True)
    if args.cp_std_alpha is not None:
        cp_std_cfg = replace(cp_std_cfg, alpha=float(args.cp_std_alpha))

    return replace(
        config,
        base=base_cfg,
        epinet=ep_cfg,
        ensemble=ensemble_cfg,
        mc_dropout=mc_cfg,
        benchmark=benchmark_cfg,
        cp_std=cp_std_cfg,
        reproducibility=reproducibility_cfg,
        reference=reference_cfg,
    )


def _split_dataset(raw_data: list[str], *, train_count: int, split_seed: int):
    dataset = TrajectoryDataset(raw_data, numpy_dtype=np.float32)
    train_idx, val_idx, test_idx = split_indices_fixed_holdout(
        len(dataset),
        train_count=int(train_count),
        val_count=FIXED_CALIBRATION_COUNT,
        test_count=FIXED_TEST_COUNT,
        seed=int(split_seed),
    )
    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
    )


def main(
    *,
    uq_method: str | None = None,
    run_tag_suffix: str = "",
    cli_args: argparse.Namespace | None = None,
) -> None:
    stage = getattr(cli_args, "stage", None) or "all"
    config = get_config()
    if cli_args is not None:
        config = _apply_overrides(config, cli_args)

    runtime = verify_runtime()
    if stage != "evaluate" and len({config.base.seed, config.epinet.seed, config.reproducibility.split_seed, config.reference.seed}) != 1:
        raise ValueError("Use one configured seed for generation, splitting, and training.")
    uq_method = normalize_uq_method(UQ_METHOD_EPINET if uq_method is None else uq_method)
    run_tag = training_run_tag(
        uq_method=uq_method,
        run_tag_suffix=run_tag_suffix,
        num_train_trajectories=int(config.base.num_train_trajectories),
        epistemic_idx_distribution=config.epinet.epistemic_idx_distribution,
    )
    if getattr(cli_args, "released_checkpoint", False):
        output = None if cli_args.output_root is None else cli_args.output_root / "results" / run_tag
        evaluate_released(artifact_method_dir_name(uq_method), config.epinet.epistemic_idx_distribution,
                          output=output, samples=cli_args.uq_num_samples)
        return

    output_root = getattr(cli_args, "output_root", None)
    models_root = MODELS_DIR if output_root is None else Path(output_root) / "models"
    results_root = RESULTS_DIR if output_root is None else Path(output_root) / "results"
    train_folder = f"{config.base.num_train_trajectories}_train_traj"
    method_models_dir = models_root / train_folder / artifact_method_dir_name(uq_method)
    benchmark_results_dir = results_root / train_folder
    method_results_dir = benchmark_results_dir / artifact_method_dir_name(uq_method)

    checkpoints = RunCheckpoint(method_models_dir, run_tag, config)
    if stage == "evaluate":
        checkpoints = checkpoints.read(
            samples=cli_args.uq_num_samples,
            calibrate=cli_args.cp_std_enabled,
            alpha=cli_args.cp_std_alpha,
        )
        config = checkpoints.config

    reference = validate_reference(DATA_DIR, config.reference)
    if stage == "evaluate":
        state, cache = restore_run(artifact_method_dir_name(uq_method), checkpoints)
        train_idx, val_idx, test_idx = cache.train_idx, cache.val_idx, cache.test_idx
    else:
        raw_data = load_raw_trajectories(DATA_DIR)
        train_idx, val_idx, test_idx = _split_dataset(
            raw_data,
            train_count=config.base.num_train_trajectories,
            split_seed=config.reproducibility.split_seed,
        )
        print(
            "Trajectory split counts: "
            f"train={int(train_idx.size)}, val={int(val_idx.size)}, test={int(test_idx.size)}"
        )

    method_models_dir.mkdir(parents=True, exist_ok=True)
    method_results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = method_results_dir / f"{run_tag}_manifest.json"
    if stage == "train" and manifest_path.exists():
        raise FileExistsError(manifest_path)
    if manifest_path.exists():
        verify_completed_run(manifest_path, dataset_sha256=reference["dataset_sha256"], config=asdict(config))
        print(f"Verified completed run: {manifest_path}")
        return
    manifest = None
    if stage != "train":
        manifest = {
            "status": "running", "run_tag": run_tag, "config": asdict(config), "runtime": runtime,
            "dataset_sha256": reference["dataset_sha256"], "source_sha256": source_hashes(),
            "automatic_continuation": False, "automatic_retry": False,
        }
        write_json(manifest_path, manifest)
    try:
        if stage == "evaluate":
            train_elapsed = checkpoints.seconds
        else:
            checkpoints.clear()
            state, train_elapsed = train_method(
                config=config, uq_method=uq_method, run_tag=run_tag, raw_data=raw_data,
                train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
                method_models_dir=method_models_dir, method_results_dir=method_results_dir,
            )
            checkpoints.write(train_elapsed)
        if stage == "train":
            print(f"Saved trained checkpoint: {checkpoints.path}")
            return
        row = evaluate_method(
            config=config, uq_method=uq_method, run_tag=run_tag, state=state, train_elapsed_sec=train_elapsed,
            train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, method_results_dir=method_results_dir,
        )
        count = config.ensemble.num_members if uq_method == UQ_METHOD_DEEP_ENSEMBLE else config.benchmark.uq_num_samples
        samples = verify_samples(method_results_dir / f"{run_tag}_samples", sample_count=count,
                                 test_indices=test_idx, calibration_indices=val_idx if config.cp_std.enabled else [])
        physical = physical_diagnostics(method_results_dir / f"{run_tag}_samples", config.reference)
        paths = list(method_models_dir.glob(f"*{run_tag}*")) + list(method_results_dir.glob(f"*{run_tag}*"))
        if uq_method == UQ_METHOD_EPINET:
            paths += list(method_models_dir.glob("base_*.msgpack"))
        if uq_method == UQ_METHOD_MC_DROPOUT:
            paths.append(method_models_dir / f"{build_artifact_stem('mc_dropout_model', run_tag)}.msgpack")
        manifest.update(status="complete", samples=samples, physical_diagnostics=physical,
                        metrics={k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()},
                        artifact_sha256={str(p.resolve()): checksum(p) for p in paths if p.is_file() and p != manifest_path})
        manifest["artifact_sha256"].update(samples["sample_files"])
        write_json(manifest_path, manifest)
    except BaseException as exc:
        if manifest is not None:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            write_json(manifest_path, manifest)
        raise
    print(f"Completed benchmark run for uq_method={uq_method}, run_tag={run_tag}")
    print(f"Model artifacts directory: {method_models_dir}")
    print(f"Results directory: {method_results_dir}")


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


def comparison_main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="comparison.py", description="Prepare, run, and report the five-method nonlinear oscillator comparison."
    )
    parser.add_argument("--stage", choices=("prepare", "run", "report"), default="prepare")
    args = parser.parse_args(argv)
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


if __spec__ is not None and __spec__.name == f"{__package__}.comparison":
    main = comparison_main
    if __name__ == "__main__":
        main()
elif __name__ == "__main__":
    from spenns.run_uq import main as run_experiment

    raise SystemExit(run_experiment(experiment="nonlinear_oscillator"))
