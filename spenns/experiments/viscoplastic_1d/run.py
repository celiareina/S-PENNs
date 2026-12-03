"""Train on 30 nodes, evaluate frozen models, and optionally calibrate on each test mesh."""
from __future__ import annotations

import argparse
import gc
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time

from .config import (
    DATA_DIR,
    DISTRIBUTIONS,
    EVALUATION_DATA_DIR,
    METHODS,
    NORMALIZATION_NAMES,
    OUTPUT_DIR,
    RUN,
    config_from_manifest,
    digest,
    enforce_gpu0_only_environment,
    get_config,
    method_directory,
    verify_runtime,
)

enforce_gpu0_only_environment()

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from spenns.experiments.viscoplastic_1d.trajectory_data import (
    load_raw_trajectories, load_split_cache, mesh_stats, split_indices_fixed_holdout,
    uniform_time_step,
)
from spenns.experiments.viscoplastic_1d.evaluation.rollout import backbone_rollout, forecast_input, predicted_state_mask
from spenns.experiments.viscoplastic_1d.training.backbone import build_model_from_stats, train_base
from spenns.experiments.viscoplastic_1d.training.deep_ensemble import train_deep_ensemble
from spenns.experiments.viscoplastic_1d.training.epinet import epinet_state, train_epinet
from spenns.experiments.viscoplastic_1d.training.mc_dropout import MCDropoutState, train_mc_dropout
from spenns.experiments.viscoplastic_1d.evaluation.mc_dropout import _make_rollout_fn
from spenns.experiments.viscoplastic_1d.evaluation.epinet import epistemic_indices, sample_function
from spenns.experiments.viscoplastic_1d.evaluation.phase_metrics import phase_statistics
from spenns.experiments import experiment_sources
from spenns.random_seeds import folded_key_grid
from spenns.experiments.viscoplastic_1d.evaluation.calibration import STD_FLOOR, fit_calibration
from spenns.experiments.viscoplastic_1d.float32_arrays import assert_float32, save_npz
from .evaluation.statistics import InvalidSamples, sample_moments, sample_predictions
from spenns.experiments.viscoplastic_1d.evaluation.validate_predictions import numerical_artifact_names, validate_evaluation_outputs


def write_manifest(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def check_protocols(train: dict, target: dict) -> None:
    if train["cells"] != 29:
        raise ValueError("Training requires exactly 29 cells / 30 nodes.")
    if target["cells"] not in (29, 119):
        raise ValueError("Testing requires 29 cells / 30 nodes or 119 cells / 120 nodes.")
    for name in ("loading_protocol", "material_parameters", "length", "ramp_duration",
                 "unloading_start", "duration", "terminal_hold_duration", "trajectory_count", "peak_strains"):
        if train[name] != target[name]:
            raise ValueError(f"Training and testing protocols differ in {name}.")
    if train["loading_protocol"] != "loading-unloading":
        raise ValueError("Expected the loading-unloading protocol.")
    if train["cells"] == target["cells"]:
        for name in ("stored_steps", "dt"):
            if train[name] != target[name]:
                raise ValueError(f"Training and testing must share the same time grid: {name} differs.")


def read_protocol(directory: Path) -> dict:
    protocol = json.loads((directory / "protocol.json").read_text())
    if (protocol.get("time_grid") != "uniform" or protocol.get("stored_every_timestep") is not True
            or "temporal_sampling" in protocol):
        raise ValueError("Regenerate the reference with every integration step on the uniform time grid.")
    if protocol["stored_steps"] != protocol["integration_steps"] + 1:
        raise ValueError("The reference must store every integration step, including both endpoints.")
    if digest(directory / "perzyna_data.npz") != protocol["dataset_sha256"]:
        raise ValueError(f"Dataset is incomplete or does not match its protocol: {directory}")
    return protocol


def validate_dataset(dataset, protocol: dict) -> None:
    if dataset.n_cells != protocol["cells"] or dataset.n_nodes != protocol["cells"] + 1:
        raise ValueError("Dataset and protocol mesh dimensions differ.")
    if len(dataset) != protocol["trajectory_count"] or len(dataset) != 150:
        raise ValueError("Expected 150 trajectories for the fixed 70/50/30 split.")
    if len(dataset.time) != protocol["stored_steps"]:
        raise ValueError("Dataset and protocol time dimensions differ.")
    np.testing.assert_allclose(uniform_time_step(dataset.time), protocol["dt"], rtol=4e-7, atol=0)
    np.testing.assert_allclose(dataset.time[[0, -1]], [0, protocol["duration"]], rtol=4e-7, atol=0)
    np.testing.assert_allclose(dataset.dx, protocol["length"] / protocol["cells"], rtol=4e-7)
    if not np.isfinite(dataset.z_raw).all() or not np.isfinite(dataset.accel).all():
        raise ValueError("Every reference trajectory must be finite.")


def save_stats(path: Path, stats: dict) -> None:
    names = (*NORMALIZATION_NAMES, "rho")
    assert_float32({name: stats[f"{name}_np"] for name in names})
    np.savez(path, **{f"{name}_np": np.asarray(stats[f"{name}_np"]) for name in names})


def load_stats(path: Path, cells: int, times: np.ndarray, length: float) -> dict:
    with np.load(path) as saved:
        stats = dict(saved)
    assert_float32(stats)
    for name in NORMALIZATION_NAMES:
        stats[f"{name}_jnp"] = jnp.asarray(stats[f"{name}_np"])
    return mesh_stats(stats, cells, times, length)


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
    write_manifest(manifest, report)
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
                write_manifest(manifest, report)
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
        write_manifest(manifest, report)


def require_finite_parameters(parameters) -> None:
    assert_float32(parameters)
    if not all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree_util.tree_leaves(parameters)):
        raise RuntimeError("Training produced non-finite parameters.")


def sample_batches(method: str, report: dict, models: Path, stats: dict, config, batch_size: int,
                   *, batch_trajectories: bool = False):
    """Load frozen float32 predictors; preserve realization identities across batches."""
    def params(name):
        values = serialization.msgpack_restore((models / name).read_bytes())
        require_finite_parameters(values)
        return jax.device_put(values)

    if method == "deep_ensemble":
        rollouts = []
        for member in report["members"]:
            member_stats = load_stats(models / member["normalization"], stats["n_cells"],
                                      stats["time_axis_np"], float(stats["dx_np"]) * stats["n_cells"])
            member_config = replace(config, base=replace(config.base, hidden_dim=member["hidden_dim"]))
            rollout = backbone_rollout(member_config, member_stats, params(member["params"]))
            if batch_trajectories:
                rollout = jax.jit(jax.vmap(rollout, in_axes=(0, None)))
            rollouts.append(rollout)

        def batches(reference, index):
            inputs = forecast_inputs(reference, stats["n_cells"])
            for rollout in rollouts:
                values = rollout(inputs, jnp.zeros(1, dtype=jnp.float32))
                yield values[:, None] if batch_trajectories else values[None]
    else:
        base_params = params("base.msgpack")
        if method == "spenns":
            saved = serialization.msgpack_restore((models / "epinet.msgpack").read_bytes())
            assert_float32(saved)
            for name, value in saved["normalization"].items():
                np.testing.assert_array_equal(value, stats[f"{name}_np"])
            rollout = sample_function(epinet_state(config, stats, base_params, saved))
        else:
            model = build_model_from_stats(config.base, stats, jnp.float32,
                                          dropout_rate=config.mc_dropout.dropout_rate)
            state = MCDropoutState(model, base_params, load_split_cache(models / "split_cache.npz"),
                                   stats, config, 9, {})
            rollout = _make_rollout_fn(state)
        if batch_trajectories:
            rollout = jax.jit(jax.vmap(rollout, in_axes=(0, 0)))

        def batches(reference, index):
            inputs = forecast_inputs(reference, stats["n_cells"])
            global_indices = np.atleast_1d(index)
            if method == "spenns":
                draws = epistemic_indices(config, global_indices)
            else:
                draws = folded_key_grid(base_seed=config.base.seed, iteration=0, indices=global_indices,
                                        num_samples=config.benchmark.uq_num_samples, stream_stride=1543)
            for start in range(0, draws.shape[1], batch_size):
                selected = draws[:, start:start + batch_size]
                yield rollout(inputs, jnp.asarray(selected if batch_trajectories else selected[0]))
    return batches


def forecast_inputs(reference: np.ndarray, cells: int):
    inputs = (np.stack([forecast_input(row, cells) for row in reference]) if reference.ndim == 3
              else forecast_input(reference, cells))
    return jnp.asarray(inputs, dtype=jnp.float32)


def resume_calibration_state(destination: Path, expected: dict, shape: tuple[int, ...]) -> tuple[dict, np.memmap]:
    previous = json.loads((destination / "evaluation.json").read_text())
    scores = np.load(destination / "calibration_scores.npy", mmap_mode="r+")
    if scores.dtype != np.float32:
        raise ValueError("Cannot resume historical calibration: float32 scores are required.")
    if previous["status"] not in ("calibrating", "failed", "interrupted"):
        raise ValueError("Only unfinished calibration can be resumed.")
    if previous.get("completed_test_trajectories", 0) or (destination / "calibration.npz").exists():
        raise ValueError("Calibration resume requires that testing has not started.")
    mutable = ("status", "device", "sample_batch_size", "trajectory_batch_size")
    for name, value in expected.items():
        if name not in mutable and previous.get(name) != value:
            raise ValueError(f"Cannot resume calibration: {name} changed.")
    completed = previous.get("completed_calibration_trajectories", 0)
    if not 0 <= completed <= shape[0] or scores.shape != shape or not np.isfinite(scores[:completed]).all():
        raise ValueError("Saved calibration scores are incomplete or invalid.")
    previous.setdefault("resumptions", []).append(dict(
        resumed_at_utc=datetime.now(timezone.utc).isoformat(),
        sample_batch_size=expected["sample_batch_size"], trajectory_batch_size=expected["trajectory_batch_size"],
        completed_calibration_trajectories=completed,
    ))
    previous.update(expected)
    previous.pop("error", None)
    return previous, scores


def record_evaluation_timing(evaluation: dict, phase: str, indices: np.ndarray, start: float) -> float:
    elapsed = time.perf_counter() - start
    for index in indices:
        evaluation.setdefault("trajectory_timings", []).append(dict(
            phase=phase, global_index=int(index), seconds=elapsed / len(indices),
            sample_batch_size=evaluation["sample_batch_size"], trajectory_batch_size=len(indices), batch_seconds=elapsed,
        ))
    evaluation["gpu_peak_bytes_in_use"] = jax.devices()[0].memory_stats()["peak_bytes_in_use"]
    return elapsed


def evaluate_method(method: str, data_dir: Path, output: Path, batch_size: int,
                    *, distribution: str = "half_normal", num_samples: int | None = None,
                    cp_std_enabled: bool = False, alpha: float = 0.05,
                    resume_calibration: bool = False, trajectory_batch_size: int = 1) -> None:
    if method != "spenns" and cp_std_enabled:
        raise ValueError("CP-STD applies only to S-PENNs.")
    if method == "deep_ensemble" and num_samples is not None:
        raise ValueError("Deep ensembles use their actual member count; omit --uq-num-samples.")
    if resume_calibration and not cp_std_enabled:
        raise ValueError("Calibration resume requires --cp-std-enabled.")
    if min(batch_size, trajectory_batch_size) < 1:
        raise ValueError("Batch sizes must be positive.")
    name = method_directory(method, distribution)
    models = output / "models/70_train_traj" / name
    report = json.loads((output / "evaluation_details/70_train_traj" / name / "training.json").read_text())
    if report["status"] != "complete" or report.get("dtype") != "float32" or report.get("schema_version") != 2:
        raise ValueError("Evaluation requires completed training with the current float32 artifact schema.")
    if report["method"] != method or report["method_directory"] != name:
        raise ValueError("Checkpoint method/distribution differs from the requested configuration.")
    for filename, expected in report["checkpoint_sha256"].items():
        if digest(models / filename) != expected:
            raise ValueError(f"Checkpoint changed: {filename}")
    protocol = read_protocol(data_dir)
    check_protocols(report["protocol"], protocol)
    config = config_from_manifest(report["configuration"])
    if method == "spenns" and config.epinet.epistemic_idx_distribution != distribution:
        raise ValueError("Saved epistemic distribution differs from the requested configuration.")
    config = replace(config, benchmark=replace(config.benchmark, uq_num_samples=(
        config.benchmark.uq_num_samples if num_samples is None else num_samples)),
        cp_std=replace(config.cp_std, enabled=cp_std_enabled, alpha=alpha))
    dataset = load_raw_trajectories(data_dir)
    validate_dataset(dataset, protocol)
    assert_float32((dataset.z_raw, dataset.time, dataset.accel))
    cells = dataset.n_cells
    result_directory = output / "results/70_train_traj" / name / f"{cells}cells_{cells + 1}nodes"
    destination = output / "evaluation_details/70_train_traj" / name / result_directory.name
    for directory in (result_directory, destination):
        if directory.exists() and any(directory.iterdir()) and not resume_calibration:
            raise FileExistsError(f"Preserve existing evaluation/results: {directory}")
    cal_idx = np.asarray(report["calibration_indices"])
    test_idx = np.asarray(report["test_indices"])
    train_idx = np.asarray(report["train_indices"])
    if (len(train_idx), len(cal_idx), len(test_idx)) != (70, 50, 30) or len(set(np.r_[train_idx, cal_idx, test_idx])) != 150:
        raise ValueError("Require the disjoint complete 70/50/30 trajectory split.")
    if cp_std_enabled and alpha < 1 / (len(cal_idx) + 1):
        raise ValueError("Too few calibration trajectories for the requested alpha.")
    normalization = report["members"][0]["normalization"] if method == "deep_ensemble" else "normalization.npz"
    stats = load_stats(models / normalization, cells, dataset.time, protocol["length"])
    grouped = trajectory_batch_size > 1
    batches = sample_batches(method, report, models, stats, config, batch_size, batch_trajectories=grouped)
    count = len(report["members"]) if method == "deep_ensemble" else config.benchmark.uq_num_samples
    if count < 2:
        raise ValueError("At least two predictive realizations are required.")
    mask = predicted_state_mask(n_nodes=cells + 1, n_cells=cells)
    evaluation = dict(schema_version=2, dtype="float32", status="calibrating" if cp_std_enabled else "testing",
        device=verify_runtime(), method=method, method_directory=name,
        epistemic_idx_distribution=distribution if method == "spenns" else None,
        model_path=str(models.resolve()), training_nodes=30, calibration_nodes=cells + 1 if cp_std_enabled else None,
        testing_nodes=cells + 1, calibrated=cp_std_enabled,
        calibration_dataset_path=str(data_dir.resolve()) if cp_std_enabled else None,
        testing_dataset_path=str(data_dir.resolve()), testing_dataset_sha256=protocol["dataset_sha256"],
        calibration_dataset_sha256=protocol["dataset_sha256"] if cp_std_enabled else None,
        checkpoint_sha256=report["checkpoint_sha256"], normalization_frozen=True,
        calibration_indices=cal_idx.tolist(), test_indices=test_idx.tolist(), train_indices=train_idx.tolist(),
        alpha=alpha, samples_per_trajectory=count, sample_batch_size=batch_size, trajectory_batch_size=trajectory_batch_size,
        moment_accumulation_device="gpu", moment_accumulation_dtype="float32", predictor_dtype="float32",
        future_interior_reference_hidden=True, calibration_factor_interpolation=False,
        training_dataset_sha256=report["protocol"]["dataset_sha256"],
        training_time_indices=report["time_grid"]["training_time_indices"],
        evaluation_times=dataset.time.tolist(), integration_scheme=config.base.integration_scheme,
        training_protocol=dict(reference_protocol=report["protocol"], seed=config.base.seed,
            split_seed=config.reproducibility.split_seed, optimizer=config.base.optimizer,
            learning_rate=config.base.learning_rate,
            epochs=config.mc_dropout.epochs if method == "mc_dropout" else config.base.epochs),
        resolved_configuration=asdict(config),
        training_seconds=report["training_seconds"],
        coverage_interpretation="Empirical pointwise marginal coverage, not simultaneous trajectory coverage.")
    if method == "mc_dropout":
        evaluation.update(nonfinite_rollout_policy="exclude", discarded_test_sample_indices={},
                          statistics_interpretation="Conditional on finite full-horizon rollouts; no resampling.",
                          evaluation_source_sha256={name: digest(p) for name, p in experiment_sources(RUN).items()})
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "evaluation.json"
    shape = (len(cal_idx), *dataset.z_raw.shape[1:])
    if resume_calibration:
        evaluation, scores = resume_calibration_state(destination, evaluation, shape)
    elif cp_std_enabled:
        scores = np.lib.format.open_memmap(destination / "calibration_scores.npy", mode="w+", dtype=np.float32, shape=shape)
    write_manifest(manifest, evaluation)
    try:
        qhat = None
        if cp_std_enabled:
            completed = evaluation.get("completed_calibration_trajectories", 0)
            for position in range(completed, len(cal_idx), trajectory_batch_size):
                indices = cal_idx[position:position + trajectory_batch_size]
                started = time.perf_counter()
                reference = dataset.z_raw[indices] if grouped else dataset.z_raw[indices[0]]
                inputs = indices if grouped else indices[0]
                mean, std = sample_moments(batches(reference, inputs), reference, cells, count)
                batch_scores = np.abs(reference - mean) / np.maximum(std, STD_FLOOR)
                if not np.isfinite(batch_scores).all():
                    np.savez_compressed(destination / "failed_calibration_scores.npz",
                                        scores=batch_scores, trajectory_indices=indices)
                    raise FloatingPointError("Nonfinite calibration scores; stopping without retry.")
                scores[position:position + len(indices)] = batch_scores
                scores.flush()
                evaluation["completed_calibration_trajectories"] = position + len(indices)
                record_evaluation_timing(evaluation, "calibration", indices, started)
                write_manifest(manifest, evaluation)
                print(f"{name}, {cells + 1} nodes: calibration {position + len(indices)}/{len(cal_idx)}", flush=True)
            qhat = fit_calibration(scores, alpha, mask)
            save_npz(destination / "calibration.npz", qhat=qhat, alpha=alpha, include_mask=mask,
                     time=dataset.time, calibration_indices=cal_idx, train_indices=train_idx, test_indices=test_idx,
                     training_nodes=30, calibration_nodes=cells + 1, testing_nodes=cells + 1,
                     dataset_sha256=protocol["dataset_sha256"], std_floor=STD_FLOOR)
            del scores
        evaluation["status"] = "testing"
        write_manifest(manifest, evaluation)
        rows, calibrated_rows = [], []

        for position in range(0, len(test_idx), trajectory_batch_size):
            indices = test_idx[position:position + trajectory_batch_size]
            started = time.perf_counter()
            reference = dataset.z_raw[indices] if grouped else dataset.z_raw[indices[0]]
            inputs = indices if grouped else indices[0]
            mean, std, summaries = sample_predictions(batches(reference, inputs), reference, cells, count,
                                                     exclude_nonfinite=method == "mc_dropout")
            if not grouped:
                reference, mean, std = reference[None], mean[None], std[None]
            for local, index in enumerate(indices):
                summary = summaries[local]
                if method == "mc_dropout":
                    discarded = summary["discarded_sample_indices"]
                    nonfinite_samples = summary.pop("nonfinite_samples")
                    evaluation["discarded_test_sample_indices"][str(index)] = discarded.tolist()
                    if len(discarded):
                        np.savez_compressed(destination / f"nonfinite_samples_{index}.npz",
                                            samples=nonfinite_samples, sample_indices=discarded,
                                            global_test_index=index)
                        print(f"MC dropout test {index}: excluded {len(discarded)}/{count} nonfinite rollouts.", flush=True)
                retained_count = int(summary["num_samples"])
                evaluation["finite_test_samples"] = evaluation.get("finite_test_samples", 0) + retained_count
                evaluation["num_realizations_discarded"] = (
                    evaluation.get("num_realizations_discarded", 0) + count - retained_count)
                case = dict(reference=reference[local], mean=mean[local], std=std[local],
                            lower=summary["pred_q025"], upper=summary["pred_q975"],
                            time=dataset.time, global_test_index=index, training_nodes=30, testing_nodes=cells + 1)
                options = dict(time=dataset.time, boundary_time=protocol["unloading_start"], n_nodes=cells + 1, n_cells=cells)
                rows.append(phase_statistics(case["reference"], case["mean"], case["lower"], case["upper"], **options))
                if qhat is not None:
                    radius = qhat * np.maximum(std[local], STD_FLOOR)
                    case.update(lower_calibrated=mean[local] - radius, upper_calibrated=mean[local] + radius,
                                calibration_nodes=cells + 1)
                    calibrated_rows.append(phase_statistics(case["reference"], case["mean"],
                        case["lower_calibrated"], case["upper_calibrated"], **options))
                save_npz(destination / f"test_{index}.npz", **case)
                save_npz(destination / f"paper_statistics_{index}.npz", **summary, global_test_index=index)
            evaluation["completed_test_trajectories"] = position + len(indices)
            record_evaluation_timing(evaluation, "test", indices, started)
            write_manifest(manifest, evaluation)
            print(f"{name}, {cells + 1} nodes: test {position + len(indices)}/{len(test_idx)}", flush=True)
        metrics = {metric: np.stack([row[metric] for row in rows]) for metric in rows[0]}
        if calibrated_rows:
            metrics.update({f"calibrated_{metric}": np.stack([row[metric] for row in calibrated_rows])
                            for metric in ("coverage", "mean_interval_width")})
        save_npz(destination / "phase_metrics.npz", test_indices=test_idx,
                 phase_names=["full_cycle", "loading_and_hold", "unloading"], field_names=["u", "p", "eps_vp", "theta"],
                 **metrics)
        evaluation["saved_statistics_verification"] = validate_evaluation_outputs(destination, evaluation, expected_time=dataset.time)
        for filename, expected in report["checkpoint_sha256"].items():
            if digest(models / filename) != expected:
                raise ValueError(f"Checkpoint changed during evaluation: {filename}")
        artifacts = numerical_artifact_names(test_idx, cp_std_enabled, evaluation.get("discarded_test_sample_indices"))
        evaluation.update(status="complete", finite_calibration_samples=len(cal_idx) * count if cp_std_enabled else 0,
                          artifact_sha256={name: digest(destination / name) for name in sorted(artifacts)})
    except BaseException as exc:
        if isinstance(exc, InvalidSamples):
            np.savez_compressed(destination / "failed_predictive_batch.npz", samples=np.asarray(exc.batch))
        evaluation.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                          error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_manifest(manifest, evaluation)

    from spenns.experiments.viscoplastic_1d.plot.matched_mesh import export_results
    export_results(result_directory)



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
                )
                jax.clear_caches()
                gc.collect()


if __name__ == "__main__":
    from spenns.run_uq import main as run_experiment

    raise SystemExit(run_experiment(experiment="viscoplastic_1d"))
