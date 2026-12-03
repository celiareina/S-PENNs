"""Fit and save the bar benchmark methods."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time

from ..config import (
    METHODS,
    RUN,
    digest,
    enforce_gpu0_only_environment,
    method_directory,
    verify_runtime,
)

enforce_gpu0_only_environment()

import numpy as np

from spenns.experiments.viscoplastic_1d.data.trajectory import (
    load_raw_trajectories, save_stats, split_indices_fixed_holdout,
)
from spenns.experiments.viscoplastic_1d.training.backbone import train_base
from spenns.experiments.viscoplastic_1d.training.deep_ensemble import train_deep_ensemble
from spenns.experiments.viscoplastic_1d.training.epinet import train_epinet
from spenns.experiments.viscoplastic_1d.training.mc_dropout import train_mc_dropout
from spenns.experiments import experiment_sources
from spenns.uq.artifacts import write_json

from ..data.reference import check_protocols, read_protocol, validate_dataset
from .loss_monitor import require_finite_parameters


def train_method(method: str, data_dir: Path, output: Path, config) -> None:
    if method not in METHODS:
        raise ValueError(f"Unsupported method: {method}")
    protocol = read_protocol(data_dir)
    check_protocols(protocol, protocol)
    dataset = load_raw_trajectories(data_dir)
    validate_dataset(dataset, protocol)
    time_indices = np.arange(dataset.time.size)
    train_idx, cal_idx, test_idx = split_indices_fixed_holdout(
        len(dataset), train_count=config.base.num_train_trajectories,
        val_count=50, test_count=30, seed=config.reproducibility.split_seed,
    )
    if (config.base.seed, config.epinet.seed, config.reproducibility.split_seed) != (24, 24, 24):
        raise ValueError("This example uses the single configured seed 24.")
    name = method_directory(method, config.epinet.epistemic_idx_distribution)
    models = output / "models" / "70_train_traj" / name
    history = output / "evaluation_details" / "70_train_traj" / name
    if models.exists() or history.exists():
        raise FileExistsError(f"Preserve existing run artifacts: {models}, {history}")
    models.mkdir(parents=True)
    history.mkdir(parents=True)
    manifest = history / "training.json"
    report = dict(schema_version=2, dtype="float32", status="training", method=method, method_directory=name,
                  training_nodes=30, training_cells=29,
                  started_at=datetime.now(timezone.utc).isoformat(), device=verify_runtime(),
                  configuration=asdict(config), dataset_path=str(data_dir.resolve()), protocol=protocol,
                  train_indices=train_idx.tolist(), calibration_indices=cal_idx.tolist(),
                  test_indices=test_idx.tolist(), normalization_fitted_on_training_only=True)
    report["time_grid"] = dict(
        uniform=True, stored_every_timestep=True, dt=float(dataset.dt),
        training_time_indices=time_indices.tolist(),
        training_points_per_trajectory=len(time_indices),
        training_snapshots=len(train_idx) * len(time_indices),
        reference_points_per_trajectory=len(dataset.time),
        validation_points_per_trajectory=len(dataset.time),
        derivative_method="second-order finite differences of all state snapshots at the uniform timestep",
        derivative_endpoints="second-order one-sided differences",
        rollout_time_step_unchanged=True,
    )
    print(f"Training: {len(train_idx)} trajectories x {len(time_indices)} time points; "
          f"validation: {len(cal_idx)} x {len(dataset.time)}; derivatives from each split's state snapshots.", flush=True)
    source_paths = experiment_sources(RUN)
    for name, source in source_paths.items():
        destination = history / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    report["source_sha256"] = {name: digest(p) for name, p in source_paths.items()}
    write_json(manifest, report)
    common = dict(dataset=dataset, train_idx=train_idx, val_idx=cal_idx, test_idx=test_idx, config=config)
    started = time.perf_counter()
    try:
        if method == "deep_ensemble":
            state = train_deep_ensemble(**common, iteration=0, run_tag="deep_ensemble_ntrain70",
                                        models_dir=models, results_dir=history)
            members = []
            for member in state.members:
                require_finite_parameters(member.params)
                stats_path = models / f"normalization_member{member.member_index}.npz"
                save_stats(stats_path, member.stats)
                members.append(dict(params=member.model_out_path.name, normalization=stats_path.name,
                                    hidden_dim=member.hidden_dim, seed=member.seed))
            report["members"] = members
        else:
            options = dict(**common, cache_path=models / "split_cache.npz",
                           model_out_path=models / "base.msgpack",
                           base_model_config_path=models / "base_config.npz", results_dir=history)
            if method == "spenns":
                phase_started = time.perf_counter()
                state = train_base(**options)
                report["backbone_training_seconds"] = time.perf_counter() - phase_started
                report["phase"] = "epinet"
                write_json(manifest, report)
                require_finite_parameters(state.params)
                phase_started = time.perf_counter()
                epinet = train_epinet(dataset=dataset, base_params=state.params, split_cache=state.split_cache,
                             stats=state.stats, epinet_out_path=models / "epinet.msgpack",
                             results_dir=history, config=config)
                report["epinet_training_seconds"] = time.perf_counter() - phase_started
                require_finite_parameters(epinet.learnable_params)
                require_finite_parameters(epinet.prior_params)
            else:
                state = train_mc_dropout(**options)
                require_finite_parameters(state.params)
            save_stats(models / "normalization.npz", state.stats)
        report.update(status="complete", phase="complete",
                      checkpoint_sha256={p.name: digest(p) for p in models.iterdir() if p.is_file()})
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["training_seconds"] = time.perf_counter() - started
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest, report)
