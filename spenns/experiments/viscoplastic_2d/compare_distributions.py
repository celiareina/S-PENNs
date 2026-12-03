"""Base qualification gates the three nonnegative-index S-PENNs workflows."""

from dataclasses import asdict, replace
from pathlib import Path
import argparse

from .config import (
    ACCURACY_FIELDS,
    DEFAULT_DATA_ROOT,
    DEFAULT_RUN_ROOT,
    INTERVAL_ALPHA,
    SCHEMA,
    STATE_CONVENTION,
    TrainingConfig,
    verify_runtime,
)
from spenns.experiments.viscoplastic_2d.evaluation import evaluate_base, evaluate_uq, load_base_gate
from spenns.uq.artifacts import checksum, write_json
from .training import load_checkpoint, train_base, train_epinet
from .trajectory_data import prepare


def run(source: Path, root: Path, config: TrainingConfig, *, stage="prepare", distributions=("uniform", "exponential", "half_normal")):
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
        gate_path = root/"base_first_validation/manifest.json"
        if gate_path.exists():
            load_base_gate(gate_path.parent, base_directory, source, config.rollout_dt)
        else:
            evaluate_base(base_directory, source, gate_path.parent, dt=config.rollout_dt)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--stage", choices=("prepare", "base", "all"), default="prepare")
    parser.add_argument("--base-epochs", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Frames per gradient-accumulation batch; default: full batch.")
    args = parser.parse_args(argv)
    config = replace(TrainingConfig(), base_epochs=args.base_epochs, batch_size=args.batch_size)
    run(args.data_dir, args.output_root, config, stage=args.stage)


if __name__ == "__main__":
    main()
