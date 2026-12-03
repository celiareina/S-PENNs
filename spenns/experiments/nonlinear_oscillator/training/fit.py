"""Fit the forward nonlinear oscillator methods and save their checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from spenns.uq.checkpoints import ITERATION_LABEL, ROUND, base_checkpoint_paths
from spenns.uq.artifacts import (
    UQ_METHOD_DEEP_ENSEMBLE,
    UQ_METHOD_EPINET,
    UQ_METHOD_MC_DROPOUT,
    build_artifact_stem,
    checksum,
    resolve_iteration_suffix,
    write_json,
)
from .backbone import train_base
from .deep_ensemble import train_deep_ensemble
from .epinet import train_epinet
from .mc_dropout import train_mc_dropout


def train_method(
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
):
    artifact_suffix = resolve_iteration_suffix(
        iteration=ROUND,
        iteration_label=ITERATION_LABEL,
    )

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
        return epinet_state, train_elapsed_sec
    elif uq_method == UQ_METHOD_DEEP_ENSEMBLE:
        t0 = time.perf_counter()
        ensemble_state = train_deep_ensemble(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            iteration=ROUND,
            iteration_label=ITERATION_LABEL,
            run_tag=run_tag,
            models_dir=method_models_dir,
            results_dir=method_results_dir,
            config=config,
            raw_data=raw_data,
        )
        train_elapsed_sec = float(time.perf_counter() - t0)
        return ensemble_state, train_elapsed_sec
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
        return mc_state, train_elapsed_sec
    raise ValueError(f"Unsupported uq_method: {uq_method!r}")
