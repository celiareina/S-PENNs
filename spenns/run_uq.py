from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

from spenns.uq import normalize_uq_method


EXPERIMENT_MODULES = {
    "chemical_motor": "spenns.experiments.chemical_motor.run",
    "nonlinear_oscillator": "spenns.experiments.nonlinear_oscillator.run",
    "viscoplastic_1d": "spenns.experiments.viscoplastic_1d.run",
    "viscoplastic_2d": "spenns.experiments.viscoplastic_2d.run",
}
STAGED_OPTIONS = (
    "prepared_dir", "base_model", "reference_data", "calibration_data", "dt", "output_dt", "batch_size",
    "base_validation_interval", "sample_batch_size", "trajectory_batch_size", "chunk_frames",
)
EPISTEMIC_IDX_DISTRIBUTION_CHOICES = (
    "normal",
    "half-normal",
    "half_normal",
    "uniform",
    "exponential",
)


def build_parser(*, experiment: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an S-PENN uncertainty benchmark.")
    parser.add_argument("--experiment", required=experiment is None, default=experiment,
                        choices=(experiment,) if experiment else tuple(EXPERIMENT_MODULES))
    ode = experiment in ("chemical_motor", "nonlinear_oscillator")
    method_flags = ("--method", "--uq-method") if ode else ("--method",)
    methods = ("epinet", "spenns", "deep-ensemble", "deep_ensemble", "mc-dropout", "mc_dropout")
    if experiment in (None, "viscoplastic_1d", "chemical_motor"):
        methods += ("all",)
    parser.add_argument(
        *method_flags,
        required=experiment is None,
        default="spenns" if experiment else None,
        choices=None if ode else methods,
        help="UQ method to train and evaluate. Chemical motor and viscoplastic_1d also accept all.",
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the commands for the chemical motor comparison (--method all).")
    parser.add_argument("--run-tag-suffix", default="")
    parser.add_argument("--data-dir", type=Path, default=None, help="Viscoplastic dataset directory.")
    parser.add_argument("--output-root", type=Path, default=None, help="Output directory for models and evaluation artifacts.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=None)
    parser.add_argument("--epinet-seed", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--base-epochs", type=int, default=None)
    parser.add_argument("--epinet-epochs", type=int, default=None)
    parser.add_argument("--ensemble-members", type=int, default=None)
    parser.add_argument("--mc-dropout-rate", type=float, default=None)
    parser.add_argument(
        "--epistemic-idx-distribution",
        choices=EPISTEMIC_IDX_DISTRIBUTION_CHOICES,
        default=None,
        help="Reference distribution for S-PENNs epistemic indices.",
    )
    parser.add_argument("--uq-num-samples", type=int, default=None)
    parser.add_argument("--cp-std-enabled", action="store_true")
    parser.add_argument("--cp-std-alpha", type=float, default=None)
    parser.add_argument("--stage", choices=("all", "train", "evaluate"),
                        help="Train and evaluate (default: all), train only, or evaluate saved checkpoints.")
    parser.add_argument("--released-checkpoint", action="store_true",
                        help="Evaluate a checkpoint bundled with the selected example.")
    group = parser.add_argument_group("Viscoplastic workflows")
    group.add_argument("--prepared-dir", type=Path, help="Reuse an audited training cache for a new fit.")
    group.add_argument("--base-model", type=Path, help="Reuse a complete frozen viscoplastic_2d backbone directory.")
    group.add_argument("--reference-data", type=Path,
                       help="Target-mesh collection; 1D also calibrates S-PENNs there when requested; 2D tests only.")
    group.add_argument("--calibration-data", type=Path,
                       help="Source containing the held-out validation partition on the training mesh.")
    group.add_argument("--dt", type=float, help="Evaluation RK4 step; required with --reference-data.")
    group.add_argument("--output-dt", type=float, help="Prediction/scoring snapshot interval (default: experiment config).")
    group.add_argument("--batch-size", type=int, help="Training frames per chunk (default: experiment config).")
    group.add_argument("--base-validation-interval", type=int, help="Base training-loss reporting interval (default: 1000).")
    group.add_argument("--sample-batch-size", type=int, help="UQ realizations per batch (default: experiment and mesh config).")
    group.add_argument("--trajectory-batch-size", type=int, help="Trajectories evaluated together (default: experiment config).")
    group.add_argument("--chunk-frames", type=int, help="Saved time intervals per UQ chunk (default: experiment config).")
    group = parser.add_argument_group("viscoplastic_1d options")
    group.add_argument("--resume-calibration", action="store_true", help="Resume unfinished float32 1D calibration.")
    if experiment == "viscoplastic_1d":
        parser.add_argument("--train-data-dir", dest="data_dir", type=Path)
        parser.add_argument("--test-data-dir", type=Path, action="append")
        parser.add_argument("--validation-interval", dest="base_validation_interval", type=int)
    return parser


def _compare_motor_methods(args: argparse.Namespace) -> None:
    options = []
    for name, value in vars(args).items():
        if name in ("experiment", "method", "dry_run") or value is None or value is False or value == "":
            continue
        options.append("--" + name.replace("_", "-"))
        if value is not True:
            options.append(str(value))
    for method in ("spenns", "deep_ensemble", "mc_dropout"):
        command = [sys.executable, "-m", "spenns.run_uq", "--experiment", "chemical_motor",
                   "--method", method, *options]
        print(" ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


def main(argv: list[str] | None = None, *, experiment: str | None = None) -> int:
    parser = build_parser(experiment=experiment)
    args = parser.parse_args(argv)
    ode = args.experiment in ("chemical_motor", "nonlinear_oscillator")
    if args.released_checkpoint and args.stage != "evaluate":
        parser.error("--released-checkpoint requires --stage evaluate")
    if ode:
        if args.data_dir is not None:
            parser.error("--data-dir applies only to viscoplastic_1d and viscoplastic_2d")
        supplied = ["--" + name.replace("_", "-") for name in STAGED_OPTIONS if getattr(args, name) is not None]
        if supplied:
            parser.error(f"{', '.join(supplied)} apply only to viscoplastic_1d and viscoplastic_2d")
        if args.stage == "evaluate":
            training_options = ("seed", "base_seed", "epinet_seed", "split_seed", "base_epochs", "epinet_epochs",
                                "ensemble_members", "mc_dropout_rate")
            if any(getattr(args, name) is not None for name in training_options):
                parser.error("--stage evaluate uses the checkpoint's training settings")
    if args.released_checkpoint and args.run_tag_suffix:
        parser.error("Bundled checkpoint evaluation uses the published run tag")
    if args.released_checkpoint and args.experiment != "viscoplastic_1d" and (
        args.cp_std_enabled or args.cp_std_alpha is not None
    ):
        parser.error("This bundled checkpoint evaluation uses its published calibration settings")
    if args.experiment != "viscoplastic_1d" and args.resume_calibration:
        parser.error("--resume-calibration applies only to viscoplastic_1d")
    compare_motor = args.experiment == "chemical_motor" and args.method == "all"
    if args.dry_run and not compare_motor:
        parser.error("--dry-run requires --experiment chemical_motor --method all")
    if args.method == "all" and args.experiment not in ("chemical_motor", "viscoplastic_1d"):
        parser.error("--method all applies to chemical_motor and viscoplastic_1d")
    if compare_motor:
        _compare_motor_methods(args)
        return 0
    module = importlib.import_module(EXPERIMENT_MODULES[args.experiment])
    module.main(
        uq_method="all" if args.method == "all" else str(normalize_uq_method(args.method)),
        run_tag_suffix=args.run_tag_suffix,
        cli_args=args,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
