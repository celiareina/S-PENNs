"""CLI routing for the anti-plane S-PENNs and comparison methods."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from spenns.experiments.viscoplastic_2d.config import (
    ACCURACY_FIELDS, DEFAULT_DATA_ROOT, DEFAULT_RUN_ROOT, DEFAULT_SAMPLE_BATCH_SIZE, INTERVAL_ALPHA,
    SCHEMA, STATE_CONVENTION, TrainingConfig, reference_config, verify_runtime,
)
from spenns.experiments.viscoplastic_2d.data.trajectory import load_collection, prepare
from spenns.experiments.viscoplastic_2d.evaluation.checkpoint import evaluate_base, evaluate_released, evaluate_uq, load_base_gate
from spenns.uq.artifacts import checksum, write_json
from .training.backbone import train_base
from .training.checkpoint import load_checkpoint
from .training.deep_ensemble import train_ensemble
from .training.epinet import train_epinet


def _qualify_base(base_directory: Path, source: Path, gate: Path, rollout_dt: float, *, evaluation_dt=None) -> None:
    if (gate / "manifest.json").exists():
        load_base_gate(gate, base_directory, source, rollout_dt)
    else:
        evaluate_base(base_directory, source, gate, dt=evaluation_dt)


def main(uq_method="epinet", run_tag_suffix="", cli_args=None):
    if cli_args is None:
        raise ValueError("Use spenns-run-uq --experiment viscoplastic_2d")
    args = cli_args
    if args.cp_std_alpha not in (None, INTERVAL_ALPHA):
        raise ValueError("The 2D example requires --cp-std-alpha 0.05 (95% intervals)")
    cfg = TrainingConfig()
    values = {}
    mapping = dict(seed="seed", base_epochs="base_epochs", epinet_epochs="epinet_epochs",
                   ensemble_members="ensemble_members", mc_dropout_rate="dropout_rate", uq_num_samples="uq_samples",
                   batch_size="batch_size", base_validation_interval="validation_interval")
    for option, field in mapping.items():
        value = getattr(args, option, None)
        if value is not None:
            values[field] = value
    distribution = getattr(args, "epistemic_idx_distribution", None)
    if distribution is not None:
        values["index_distribution"] = distribution.replace("-", "_")
    cfg = replace(cfg, **values)
    for name in ("base_seed", "epinet_seed", "split_seed"):
        if getattr(args, name, None) not in (None, cfg.seed):
            raise ValueError("Use one configured --seed; separate seed overrides must match it")
    if getattr(args, "trajectory_batch_size", None) not in (None, 1):
        raise ValueError("This workflow uses one loading trajectory per batch; set --trajectory-batch-size 1")
    source = (args.data_dir or DEFAULT_DATA_ROOT).resolve()
    root = (args.output_root or DEFAULT_RUN_ROOT).resolve()
    if run_tag_suffix:
        if Path(run_tag_suffix).name != run_tag_suffix or run_tag_suffix in (".", ".."):
            raise ValueError("Run suffix must be a simple directory name")
        root = root/run_tag_suffix
    if root == source or source.is_relative_to(root) or root.is_relative_to(source):
        raise ValueError("Run outputs and reference collection must not overlap")
    if getattr(args, "calibration_data", None) is not None and args.calibration_data.resolve() != source:
        raise ValueError("Calibration uses the disjoint calibration partition of --data-dir")
    if uq_method != "epinet" and (args.cp_std_enabled or args.base_model is not None):
        raise ValueError("Calibration and frozen backbone reuse apply only to S-PENNs")
    if cfg.index_distribution not in ("uniform", "exponential", "half_normal"):
        raise ValueError("Force convexity requires nonnegative epistemic indices")
    stage = args.stage or "all"
    label = f"epinet_{cfg.index_distribution}" if uq_method == "epinet" else uq_method
    model_dir = root/label
    if getattr(args, "released_checkpoint", False):
        if any(getattr(args, option) is not None for option in (
            "data_dir", "dt", "output_dt", "prepared_dir", "base_model", "calibration_data",
            "base_epochs", "epinet_epochs", "ensemble_members", "mc_dropout_rate",
            "batch_size", "base_validation_interval", "seed", "base_seed", "epinet_seed", "split_seed",
        )):
            raise ValueError("Released plate evaluation uses the published model and mesh settings. Use --reference-data to select the mesh.")
        target = (args.reference_data or DEFAULT_DATA_ROOT).resolve()
        output = None if args.output_root is None else root / "evaluation" / f"{label}_{target.name}"
        evaluate_released(
            label, target, output=output, samples=args.uq_num_samples,
            sample_batch_size=DEFAULT_SAMPLE_BATCH_SIZE if args.sample_batch_size is None else args.sample_batch_size,
            chunk_frames=10 if args.chunk_frames is None else args.chunk_frames,
        )
        return
    if stage in ("all", "train"):
        prepared = (args.prepared_dir or root/"prepared").resolve()
        arrays, metadata = prepare(source, prepared, cfg)
        if uq_method == "epinet":
            base_dir = (args.base_model or root/"base").resolve()
            if not (base_dir/"manifest.json").exists():
                train_base(arrays, metadata, prepared, base_dir, cfg)
            _qualify_base(base_dir, source, root / "base_first_validation", cfg.rollout_dt)
            train_epinet(arrays, metadata, prepared, model_dir, base_dir, cfg)
        elif uq_method == "mc_dropout":
            train_base(arrays, metadata, prepared, model_dir, cfg, dropout=True)
        elif uq_method == "deep_ensemble":
            train_ensemble(arrays, metadata, prepared, model_dir, cfg)
        else:
            raise ValueError(f"Unknown method: {uq_method}")
    if stage in ("all", "evaluate"):
        target = (args.reference_data or source).resolve()
        target_manifest = load_collection(target)
        reference = reference_config(target_manifest["config"])
        if args.output_dt is not None and abs(args.output_dt-reference.output_dt) > 1e-12:
            raise ValueError("Evaluation preserves the saved reference grid; --output-dt must match it")
        if args.reference_data is not None and args.dt is None:
            raise ValueError("Provide --dt for a target-mesh evaluation")
        calibrate = uq_method == "epinet" and target == source
        batch_size = DEFAULT_SAMPLE_BATCH_SIZE if args.sample_batch_size is None else args.sample_batch_size
        chunk_frames = 10 if args.chunk_frames is None else args.chunk_frames
        evaluate_uq(model_dir, target, root/"evaluation"/(label if target == source else f"{label}_{reference.mesh_name}"),
                    calibrate=calibrate, dt=args.dt, sample_batch_size=batch_size,
                    chunk_frames=chunk_frames, samples=args.uq_num_samples, alpha=args.cp_std_alpha)


def run(source: Path, root: Path, config: TrainingConfig, *, stage="prepare", distributions=("uniform", "exponential", "half_normal")):
    """Run the three-distribution comparison through the requested stage."""
    if stage not in ("prepare", "base", "all"):
        raise ValueError("Stage must be prepare, base or all")
    if config.cp_alpha != INTERVAL_ALPHA:
        raise ValueError("The 2D example requires 95% intervals: cp_alpha must be 0.05")
    verify_runtime()
    root.mkdir(parents=True, exist_ok=True)
    prepared = root/"prepared"
    status_path = root/"pipeline.json"
    plan = dict(schema=SCHEMA, state_convention=STATE_CONVENTION, status="running", stage="prepare",
                config=asdict(config), distributions=list(distributions),
                source=str(source.resolve()), accuracy_fields=list(ACCURACY_FIELDS),
                first_validation_gate="field RL2E including absolute temperature <= 0.10; finite; energy/work error <= 0.01",
                automatic_retry=False, automatic_continuation=False)
    write_json(status_path, plan)
    try:
        arrays, metadata = prepare(source, prepared, config)
        if stage == "prepare":
            plan.update(status="prepared", stage="prepare")
            write_json(status_path, plan)
            return plan
        base_directory = root/"base"
        if not (base_directory/"manifest.json").exists():
            plan["stage"] = "train_base"
            write_json(status_path, plan)
            train_base(arrays, metadata, prepared, base_directory, config)
        else:
            _, base_record = load_checkpoint(base_directory)
            if base_record["prepared_sha256"] != checksum(prepared/"manifest.json"):
                raise ValueError("Existing base uses different data")
            base_settings = ("seed", "width", "layers", "base_epochs", "learning_rate", "weight_decay", "batch_size", "retained_stride")
            if any(base_record["training"][name] != getattr(config, name) for name in base_settings):
                raise ValueError("Existing base training settings differ")
        plan["stage"] = "base_first_validation"
        write_json(status_path, plan)
        _qualify_base(base_directory, source, root / "base_first_validation", config.rollout_dt,
                      evaluation_dt=config.rollout_dt)
        if stage == "base":
            plan.update(status="base_passed", stage="base_first_validation")
            write_json(status_path, plan)
            return plan
        for distribution in distributions:
            cfg = replace(config, index_distribution=distribution)
            directory = root/f"epinet_{distribution}"
            plan["stage"] = f"train_{distribution}"
            write_json(status_path, plan)
            if not (directory/"manifest.json").exists():
                train_epinet(arrays, metadata, prepared, directory, base_directory, cfg)
            else:
                _, saved = load_checkpoint(directory)
                if saved["training"] != asdict(cfg):
                    raise ValueError("Existing Epinet settings differ")
            plan["stage"] = f"calibrate_test_{distribution}"
            write_json(status_path, plan)
            evaluate_uq(directory, source, root/"evaluation"/distribution)
        plan.update(status="complete", stage="complete")
        write_json(status_path, plan)
        return plan
    except Exception as error:
        plan.update(status="failed", error=str(error))
        write_json(status_path, plan)
        raise


def comparison_main(argv=None):
    parser = argparse.ArgumentParser(
        prog="comparison.py", description="Base qualification gates the three nonnegative-index S-PENNs workflows."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--stage", choices=("prepare", "base", "all"), default="prepare")
    parser.add_argument("--base-epochs", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Frames per gradient-accumulation batch; default: full batch.")
    args = parser.parse_args(argv)
    config = replace(TrainingConfig(), base_epochs=args.base_epochs, batch_size=args.batch_size)
    run(args.data_dir, args.output_root, config, stage=args.stage)


if __spec__ is not None and __spec__.name == f"{__package__}.comparison":
    main = comparison_main
    if __name__ == "__main__":
        main()
elif __name__ == "__main__":
    from spenns.run_uq import main as run_experiment

    raise SystemExit(run_experiment(experiment="viscoplastic_2d"))
