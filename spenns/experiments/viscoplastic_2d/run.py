"""CLI routing for the anti-plane S-PENNs and comparison methods."""

from dataclasses import replace
from pathlib import Path
from spenns.experiments.viscoplastic_2d.config import (
    DEFAULT_DATA_ROOT, DEFAULT_RUN_ROOT, DEFAULT_SAMPLE_BATCH_SIZE, INTERVAL_ALPHA,
    TrainingConfig, reference_config,
)
from spenns.experiments.viscoplastic_2d.trajectory_data import load_collection, prepare
from spenns.experiments.viscoplastic_2d.evaluation import evaluate_base, evaluate_uq, load_base_gate
from .training import train_base, train_ensemble, train_epinet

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
    if stage in ("all", "train"):
        prepared = (args.prepared_dir or root/"prepared").resolve()
        arrays, metadata = prepare(source, prepared, cfg)
        if uq_method == "epinet":
            base_dir = (args.base_model or root/"base").resolve()
            if not (base_dir/"manifest.json").exists():
                train_base(arrays, metadata, prepared, base_dir, cfg)
            gate = root/"base_first_validation"
            if not (gate/"manifest.json").exists():
                evaluate_base(base_dir, source, gate)
            else:
                load_base_gate(gate, base_dir, source, cfg.rollout_dt)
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


if __name__ == "__main__":
    from spenns.run_uq import main as run_experiment

    raise SystemExit(run_experiment(experiment="viscoplastic_2d"))
