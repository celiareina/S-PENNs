from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from spenns.experiments.chemical_motor.config import (
    DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    enforce_gpu0_only_environment,
    get_config,
    get_gpu0_device_description,
)

enforce_gpu0_only_environment()

import numpy as np

from spenns.uq.checkpoints import RunCheckpoint

from spenns.uq.artifacts import (
    UQ_METHOD_EPINET,
    artifact_method_dir_name,
    training_run_tag,
    normalize_uq_method,
    normalize_token,
)
from spenns.experiments.chemical_motor.data.trajectory import (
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

    seed = getattr(args, "seed", None)
    if seed is not None:
        seed = int(seed)
        base_cfg = replace(base_cfg, seed=seed)
        ep_cfg = replace(ep_cfg, seed=seed)
        reproducibility_cfg = replace(reproducibility_cfg, split_seed=seed)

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
    )


def _wipe_method_artifacts(
    *,
    method_models_dir: Path,
    method_results_dir: Path,
    run_tag: str,
) -> None:
    run_tag = str(run_tag).strip()
    cleanup_globs = (
        f"*_{run_tag}_member*_iter_*",
        f"*_{run_tag}_member*.*",
        f"*_{run_tag}_iter_*",
        f"*_{run_tag}.*",
    )
    for root in (method_models_dir, method_results_dir):
        if not root.exists():
            continue
        for pattern in cleanup_globs:
            for path in root.glob(pattern):
                if path.is_file():
                    path.unlink()


def _split_dataset(raw_data: np.ndarray, *, train_count: int, split_seed: int):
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

    _ = get_gpu0_device_description()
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

    if stage != "evaluate":
        _wipe_method_artifacts(
            method_models_dir=method_models_dir,
            method_results_dir=method_results_dir,
            run_tag=run_tag,
        )
    method_models_dir.mkdir(parents=True, exist_ok=True)
    method_results_dir.mkdir(parents=True, exist_ok=True)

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
    evaluate_method(
        config=config, uq_method=uq_method, run_tag=run_tag, state=state, train_elapsed_sec=train_elapsed,
        train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, method_results_dir=method_results_dir,
    )
    print(f"Completed benchmark run for uq_method={uq_method}, run_tag={run_tag}")
    print(f"Model artifacts directory: {method_models_dir}")
    print(f"Results directory: {method_results_dir}")


if __name__ == "__main__":
    from spenns.run_uq import main as run_experiment

    raise SystemExit(run_experiment(experiment="chemical_motor"))
