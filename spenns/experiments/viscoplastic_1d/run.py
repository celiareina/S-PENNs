"""Run the bar training and evaluation stages."""
from __future__ import annotations

import argparse
import gc
from dataclasses import replace
from pathlib import Path

from .config import (
    DATA_DIR,
    DISTRIBUTIONS,
    EVALUATION_DATA_DIR,
    METHODS,
    OUTPUT_DIR,
    enforce_gpu0_only_environment,
    get_config,
    verify_runtime,
)

enforce_gpu0_only_environment()

import jax


from .evaluation.checkpoint import evaluate_method
from .training.fit import train_method


UNSUPPORTED_OPTIONS = (
    "prepared_dir", "base_model", "calibration_data", "dt", "output_dt", "batch_size",
    "chunk_frames",
)


def _overrides(args: argparse.Namespace, names: dict[str, str]) -> dict:
    return {field: getattr(args, option) for field, option in names.items() if getattr(args, option, None) is not None}


def main(*, uq_method: str, run_tag_suffix: str, cli_args: argparse.Namespace) -> None:
    if run_tag_suffix:
        raise ValueError("Use --output-root for a separate experiment; viscoplastic_1d does not use --run-tag-suffix.")
    args = cli_args
    config = get_config()
    method = "spenns" if uq_method == "epinet" else uq_method
    if method not in (*METHODS, "all"):
        raise ValueError(f"Unsupported method: {method}")
    for name in ("seed", "base_seed", "epinet_seed", "split_seed"):
        if getattr(args, name, None) not in (None, 24):
            raise ValueError("This example uses the single configured seed 24.")
    if any(getattr(args, name, None) is not None for name in UNSUPPORTED_OPTIONS):
        raise ValueError("These options apply only to viscoplastic_2d, not viscoplastic_1d.")
    distribution = (args.epistemic_idx_distribution or config.epinet.epistemic_idx_distribution).replace("-", "_")
    if distribution not in DISTRIBUTIONS:
        raise ValueError("Use half-normal, uniform or exponential epistemic indices.")
    specific = {
        "spenns": ("ensemble_members", "mc_dropout_rate"),
        "deep_ensemble": ("epinet_epochs", "epistemic_idx_distribution", "mc_dropout_rate", "uq_num_samples"),
        "mc_dropout": ("epinet_epochs", "epistemic_idx_distribution", "ensemble_members"),
        "all": (),
    }
    if any(getattr(args, name, None) is not None for name in specific[method]):
        raise ValueError(f"Options do not apply to {method}; ensembles use their actual member count.")
    if method not in ("spenns", "all") and (args.cp_std_enabled or args.cp_std_alpha is not None):
        raise ValueError("CP-STD applies only to S-PENNs.")
    stage = args.stage or "all"
    calibration = replace(
        config.cp_std,
        enabled=method in ("spenns", "all") and stage != "train" and (args.cp_std_enabled or config.cp_std.enabled),
        **_overrides(args, {"alpha": "cp_std_alpha"}),
    )
    if args.cp_std_alpha is not None and not calibration.enabled:
        raise ValueError("--cp-std-alpha requires CP-STD enabled in config.py or --cp-std-enabled.")
    targets = getattr(args, "test_data_dir", None)
    if targets and args.reference_data is not None:
        raise ValueError("Use either --reference-data or --test-data-dir.")
    targets = targets or [args.reference_data or EVALUATION_DATA_DIR]
    resume = getattr(args, "resume_calibration", False)
    if resume and (stage != "evaluate" or not calibration.enabled or method != "spenns"):
        raise ValueError("Calibration resume requires --stage evaluate --method spenns and CP-STD enabled.")
    if stage == "train" and (args.cp_std_enabled or args.reference_data is not None or getattr(args, "test_data_dir", None)):
        raise ValueError("Calibration and target-reference options require --stage evaluate or all.")
    if stage == "evaluate" and any(getattr(args, name, None) is not None for name in (
        "base_epochs", "epinet_epochs", "ensemble_members", "mc_dropout_rate", "data_dir",
        "base_validation_interval",
    )):
        raise ValueError("Training overrides do not apply to --stage evaluate; it uses saved settings.")
    if calibration.enabled and calibration.alpha < 1 / 51:
        raise ValueError("Too few calibration trajectories for the requested alpha.")
    config = replace(config,
        base=replace(config.base, **_overrides(args, {
            "epochs": "base_epochs", "validation_interval": "base_validation_interval",
        })),
        epinet=replace(config.epinet, epistemic_idx_distribution=distribution,
                       **_overrides(args, {"epinet_epochs": "epinet_epochs"})),
        ensemble=replace(config.ensemble, **_overrides(args, {"num_members": "ensemble_members"})),
        mc_dropout=replace(config.mc_dropout, **_overrides(args, {"epochs": "base_epochs", "dropout_rate": "mc_dropout_rate"})),
        benchmark=replace(config.benchmark, **_overrides(args, {
            "uq_num_samples": "uq_num_samples", "sample_batch_size": "sample_batch_size",
            "trajectory_batch_size": "trajectory_batch_size",
        })),
        cp_std=calibration,
    )
    if config.epinet.epinet_epochs < 1:
        raise ValueError("Epinet epochs must be positive.")
    root = args.output_root or OUTPUT_DIR
    checkpoint_root = None
    if getattr(args, "released_checkpoint", False):
        checkpoint_root = Path(__file__).resolve().parents[3] / "checkpoints" / "viscoplastic_1d"
    print(f"Verified {verify_runtime()}; float32", flush=True)
    methods = METHODS if method == "all" else (method,)
    if stage in ("all", "train"):
        for selected in methods:
            train_method(selected, args.data_dir or DATA_DIR, root, config)
            jax.clear_caches()
            gc.collect()
    if stage in ("all", "evaluate"):
        for selected in methods:
            for target in targets:
                evaluate_method(
                    selected, target, root, config.benchmark.sample_batch_size,
                    distribution=distribution,
                    num_samples=config.benchmark.uq_num_samples if selected != "deep_ensemble" else None,
                    cp_std_enabled=calibration.enabled and selected == "spenns",
                    alpha=calibration.alpha,
                    resume_calibration=resume,
                    trajectory_batch_size=config.benchmark.trajectory_batch_size,
                    checkpoint_root=checkpoint_root,
                )
                jax.clear_caches()
                gc.collect()


if __name__ == "__main__":
    from spenns.run_uq import main as run_experiment

    raise SystemExit(run_experiment(experiment="viscoplastic_1d"))
