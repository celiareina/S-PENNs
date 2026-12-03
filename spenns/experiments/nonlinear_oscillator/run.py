from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from .config import (
    DATA_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    enforce_gpu0_only_environment,
    get_config,
    verify_runtime,
)

enforce_gpu0_only_environment()

import numpy as np

from spenns.uq.artifacts import (
    UQ_METHOD_DEEP_ENSEMBLE,
    UQ_METHOD_EPINET,
    UQ_METHOD_MC_DROPOUT,
    append_log,
    artifact_method_dir_name,
    build_artifact_stem,
    training_run_tag,
    normalize_uq_method,
    normalize_token,
    resolve_iteration_suffix,
)
from spenns.random_seeds import seed_manifest
from spenns.uq.scoring import FORECAST_TIME_START_IDX
from spenns.experiments.base_checkpoint import base_checkpoint_paths
from spenns.uq.artifacts import checksum, write_json
from .evaluation.verify_run import source_hashes, validate_reference, verify_completed_run, verify_samples
from spenns.experiments.nonlinear_oscillator.evaluation.physical_diagnostics import summarize as physical_diagnostics
from spenns.experiments.nonlinear_oscillator.trajectory_data import (
    DEFAULT_FIXED_TEST_COUNT,
    DEFAULT_FIXED_VAL_COUNT,
    TrajectoryDataset,
    load_raw_trajectories,
    split_indices_fixed_holdout,
)
from spenns.experiments.nonlinear_oscillator.evaluation.backbone import run_base_evaluation
from spenns.experiments.nonlinear_oscillator.evaluation.deep_ensemble import run_ensemble_uq_evaluation
from spenns.experiments.nonlinear_oscillator.evaluation.mc_dropout import run_mc_dropout_uq_evaluation
from spenns.experiments.nonlinear_oscillator.training.backbone import train_base
from spenns.experiments.nonlinear_oscillator.training.deep_ensemble import train_deep_ensemble
from spenns.experiments.nonlinear_oscillator.training.epinet import make_epinet_predict_fn, train_epinet
from spenns.experiments.nonlinear_oscillator.training.mc_dropout import train_mc_dropout
from spenns.experiments.nonlinear_oscillator.evaluation.epinet import run_epinet_uq_evaluation

BENCHMARK_ROUND_INDEX = 0
BENCHMARK_ARTIFACT_ITERATION_LABEL = ""
FIXED_CALIBRATION_COUNT = DEFAULT_FIXED_VAL_COUNT
FIXED_TEST_COUNT = DEFAULT_FIXED_TEST_COUNT
FIRST_TEST_TRAJECTORY_INDEX = 0


def _format_rl2e_values(rl2e) -> str:
    values = np.asarray(rl2e, dtype=np.float32).reshape(-1)
    return "[" + ", ".join(f"{value:.6e}" for value in values) + "]"


def _effective_uq_num_samples(config) -> int:
    # Keep all stochastic UQ methods on a single, clamped sample-count source.
    return max(1, int(config.benchmark.uq_num_samples))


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


def _run_single_method(
    *,
    config,
    uq_method: str,
    run_tag: str,
    raw_data: list[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    method_models_dir: Path,
    method_results_dir: Path,
) -> dict:
    artifact_suffix = resolve_iteration_suffix(
        iteration=BENCHMARK_ROUND_INDEX,
        iteration_label=BENCHMARK_ARTIFACT_ITERATION_LABEL,
    )
    uq_num_samples = _effective_uq_num_samples(config)

    if uq_method == UQ_METHOD_EPINET:
        base_paths = base_checkpoint_paths(
            method_models_dir,
            num_train_trajectories=config.base.num_train_trajectories,
        )
        epinet_path = method_models_dir / f"{build_artifact_stem('epinet', run_tag, suffix=artifact_suffix)}.msgpack"

        t0 = time.perf_counter()
        train_outputs = train_base(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            cache_path=base_paths.cache_path,
            model_out_path=base_paths.model_path,
            base_model_config_path=base_paths.config_path,
            base_metadata_path=base_paths.metadata_path,
            results_dir=method_results_dir,
            config=config,
            raw_data=raw_data,
        )
        base_train_elapsed_sec = float(time.perf_counter() - t0)
        timing_path = method_models_dir / "base_training.json"
        if timing_path.exists():
            timing = json.loads(timing_path.read_text())
            if timing["checkpoint_sha256"] != checksum(base_paths.model_path):
                raise ValueError("Backbone timing belongs to another checkpoint.")
            base_train_elapsed_sec = timing["training_seconds"]
        else:
            write_json(timing_path, {"training_seconds": base_train_elapsed_sec,
                                    "checkpoint_sha256": checksum(base_paths.model_path)})

        base_eval = run_base_evaluation(
            params=train_outputs.params,
            stats=train_outputs.stats,
            results_dir=method_results_dir,
            iteration=BENCHMARK_ROUND_INDEX,
            strategy=run_tag,
            config=config,
            sample_index=FIRST_TEST_TRAJECTORY_INDEX,
        )
        if base_eval is None:
            raise RuntimeError("Base evaluation returned None.")
        print(
            "Base RL2E (first test trajectory): "
            f"{_format_rl2e_values(base_eval.rl2e)}"
        )

        t0 = time.perf_counter()
        epinet_state = train_epinet(
            base_params=train_outputs.params,
            split_cache=train_outputs.split_cache,
            stats=train_outputs.stats,
            epinet_out_path=epinet_path,
            results_dir=method_results_dir,
            config=config,
            raw_data=raw_data,
        )
        train_elapsed_sec = base_train_elapsed_sec + float(time.perf_counter() - t0)

        uq_eval = run_epinet_uq_evaluation(
            epinet_state,
            results_dir=method_results_dir,
            iteration=BENCHMARK_ROUND_INDEX,
            strategy=run_tag,
            num_samples=uq_num_samples,
            sample_index=FIRST_TEST_TRAJECTORY_INDEX,
            predict_fn=make_epinet_predict_fn(epinet_state),
            iteration_label=BENCHMARK_ARTIFACT_ITERATION_LABEL,
            run_structure_diagnostics=True,
        )
        if uq_eval is None:
            raise RuntimeError("S-PENNs evaluation returned None.")
        print(
            "Epinet mean prediction RL2E (first test trajectory): "
            f"{_format_rl2e_values(uq_eval.rl2e)}"
        )
        method_metrics = {
            "epinet_degeneracy": float(
                epinet_state.training_metrics.get("epinet_degeneracy_value", float("nan"))
            ),
            "ensemble_member_count": np.nan,
            "mc_dropout_rate": np.nan,
        }
    elif uq_method == UQ_METHOD_DEEP_ENSEMBLE:
        t0 = time.perf_counter()
        ensemble_state = train_deep_ensemble(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            iteration=BENCHMARK_ROUND_INDEX,
            iteration_label=BENCHMARK_ARTIFACT_ITERATION_LABEL,
            run_tag=run_tag,
            models_dir=method_models_dir,
            results_dir=method_results_dir,
            config=config,
            raw_data=raw_data,
        )
        train_elapsed_sec = float(time.perf_counter() - t0)

        uq_eval = run_ensemble_uq_evaluation(
            ensemble_state,
            results_dir=method_results_dir,
            iteration=BENCHMARK_ROUND_INDEX,
            strategy=run_tag,
            num_samples=1,
            sample_index=int(config.benchmark.eval_sample_index),
            iteration_label=BENCHMARK_ARTIFACT_ITERATION_LABEL,
            run_structure_diagnostics=True,
        )
        if uq_eval is None:
            raise RuntimeError("Deep ensemble evaluation returned None.")
        method_metrics = {
            "epinet_degeneracy": np.nan,
            "ensemble_member_count": int(len(ensemble_state.members)),
            "mc_dropout_rate": np.nan,
        }
    elif uq_method == UQ_METHOD_MC_DROPOUT:
        cache_path = method_models_dir / f"{build_artifact_stem('data_cache', run_tag, suffix=artifact_suffix)}.npz"
        base_model_config_path = method_models_dir / f"{build_artifact_stem('base_model_config', run_tag)}.npz"
        mc_model_path = method_models_dir / f"{build_artifact_stem('mc_dropout_model', run_tag, suffix=artifact_suffix)}.msgpack"

        t0 = time.perf_counter()
        mc_state = train_mc_dropout(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            cache_path=cache_path,
            model_out_path=mc_model_path,
            base_model_config_path=base_model_config_path,
            results_dir=method_results_dir,
            config=config,
            raw_data=raw_data,
        )
        train_elapsed_sec = float(time.perf_counter() - t0)

        uq_eval = run_mc_dropout_uq_evaluation(
            mc_state,
            results_dir=method_results_dir,
            iteration=BENCHMARK_ROUND_INDEX,
            strategy=run_tag,
            num_samples=uq_num_samples,
            sample_index=int(config.benchmark.eval_sample_index),
            iteration_label=BENCHMARK_ARTIFACT_ITERATION_LABEL,
            run_structure_diagnostics=True,
        )
        if uq_eval is None:
            raise RuntimeError("MC Dropout evaluation returned None.")
        method_metrics = {
            "epinet_degeneracy": np.nan,
            "ensemble_member_count": np.nan,
            "mc_dropout_rate": float(config.mc_dropout.dropout_rate),
        }
    else:
        raise ValueError(f"Unsupported uq_method: {uq_method!r}")

    inference_elapsed_sec = float(uq_eval.inference_elapsed_sec)
    total_elapsed_sec = float(train_elapsed_sec + inference_elapsed_sec)
    rl2e = np.asarray(uq_eval.rl2e, dtype=np.float32)
    full_test_rl2e = (
        np.asarray(uq_eval.full_test_rl2e, dtype=np.float32)
        if uq_eval.full_test_rl2e is not None
        else np.empty((0, rl2e.size), dtype=np.float32)
    )
    full_test_rl2e_mean = float(np.nanmean(full_test_rl2e)) if full_test_rl2e.size else float("nan")

    method_results_dir.mkdir(parents=True, exist_ok=True)
    metrics_npz = method_results_dir / f"{build_artifact_stem('benchmark_metrics', run_tag)}.npz"
    np.savez(
        metrics_npz,
        uq_method=np.array(uq_method),
        run_tag=np.array(run_tag),
        rl2e=rl2e,
        full_test_rl2e=full_test_rl2e,
        evaluation_time_start_idx=np.array(FORECAST_TIME_START_IDX, dtype=np.int64),
        train_elapsed_sec=np.array(train_elapsed_sec, dtype=np.float32),
        inference_elapsed_sec=np.array(inference_elapsed_sec, dtype=np.float32),
        total_elapsed_sec=np.array(total_elapsed_sec, dtype=np.float32),
        train_size=np.array(train_idx.size, dtype=np.int64),
        val_size=np.array(val_idx.size, dtype=np.int64),
        test_size=np.array(test_idx.size, dtype=np.int64),
        **seed_manifest(
            base_seed=int(config.base.seed),
            epinet_seed=int(config.epinet.seed),
            split_seed=int(config.reproducibility.split_seed),
            iteration=BENCHMARK_ROUND_INDEX,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        ),
    )

    row = {
        "uq_method": uq_method,
        "run_tag": run_tag,
        "train_size": int(train_idx.size),
        "val_size": int(val_idx.size),
        "test_size": int(test_idx.size),
        "train_elapsed_sec": train_elapsed_sec,
        "inference_elapsed_sec": inference_elapsed_sec,
        "total_elapsed_sec": total_elapsed_sec,
        "full_test_rl2e_mean": full_test_rl2e_mean,
        "uq_num_samples": uq_num_samples,
        "first_law_pass_base": uq_eval.first_law_pass_base,
        "first_law_pass_full": uq_eval.first_law_pass_full,
        "second_law_pass_base": uq_eval.second_law_pass_base,
        "second_law_pass_full": uq_eval.second_law_pass_full,
        "cp_std_enabled": bool(
            False if getattr(uq_eval, "cp_std_enabled", None) is None else uq_eval.cp_std_enabled
        ),
        "cp_std_marginal_violation_mean": float(
            np.nan
            if getattr(uq_eval, "cp_std_marginal_violation_mean", None) is None
            else uq_eval.cp_std_marginal_violation_mean
        ),
    }
    row.update(method_metrics)
    for dim, value in enumerate(rl2e):
        row[f"rl2e_dim{dim}"] = float(value)

    append_log(method_results_dir / f"{build_artifact_stem('benchmark_log', run_tag)}.csv", row)
    return row


def main(
    *,
    uq_method: str | None = None,
    run_tag_suffix: str = "",
    cli_args: argparse.Namespace | None = None,
) -> None:
    config = get_config()
    if cli_args is not None:
        config = _apply_overrides(config, cli_args)

    runtime = verify_runtime()
    if len({config.base.seed, config.epinet.seed, config.reproducibility.split_seed, config.reference.seed}) != 1:
        raise ValueError("Use one configured seed for generation, splitting, and training.")
    uq_method = normalize_uq_method(UQ_METHOD_EPINET if uq_method is None else uq_method)
    run_tag = training_run_tag(
        uq_method=uq_method,
        run_tag_suffix=run_tag_suffix,
        num_train_trajectories=int(config.base.num_train_trajectories),
        epistemic_idx_distribution=config.epinet.epistemic_idx_distribution,
    )

    reference = validate_reference(DATA_DIR, config.reference)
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

    output_root = getattr(cli_args, "output_root", None)
    models_root = MODELS_DIR if output_root is None else Path(output_root) / "models"
    results_root = RESULTS_DIR if output_root is None else Path(output_root) / "results"
    train_folder = f"{config.base.num_train_trajectories}_train_traj"
    method_models_dir = models_root / train_folder / artifact_method_dir_name(uq_method)
    benchmark_results_dir = results_root / train_folder
    method_results_dir = benchmark_results_dir / artifact_method_dir_name(uq_method)

    method_models_dir.mkdir(parents=True, exist_ok=True)
    method_results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = method_results_dir / f"{run_tag}_manifest.json"
    if manifest_path.exists():
        verify_completed_run(manifest_path, dataset_sha256=reference["dataset_sha256"], config=asdict(config))
        print(f"Verified completed run: {manifest_path}")
        return
    manifest = {"status": "running", "run_tag": run_tag, "config": asdict(config), "runtime": runtime,
                "dataset_sha256": reference["dataset_sha256"], "source_sha256": source_hashes(),
                "automatic_continuation": False, "automatic_retry": False}
    write_json(manifest_path, manifest)
    try:
        row = _run_single_method(
            config=config, uq_method=uq_method, run_tag=run_tag, raw_data=raw_data,
            train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
            method_models_dir=method_models_dir, method_results_dir=method_results_dir,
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
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(manifest_path, manifest)
        raise
    print(f"Completed benchmark run for uq_method={uq_method}, run_tag={run_tag}")
    print(f"Model artifacts directory: {method_models_dir}")
    print(f"Results directory: {method_results_dir}")


if __name__ == "__main__":
    from spenns.run_uq import main as run_experiment

    raise SystemExit(run_experiment(experiment="nonlinear_oscillator"))
