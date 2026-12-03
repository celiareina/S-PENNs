"""Backbone checkpoint reuse and saved settings for staged ODE runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass, replace
import json
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
from flax import serialization

from spenns.uq import UQ_METHOD_EPINET
from spenns.uq.artifacts import (
    array_tree_fingerprint, build_artifact_stem, make_run_tag, matches_npz_metadata, write_json,
)

BASE_CHECKPOINT_METADATA_VERSION = 1
TRAINED_PARAMETER_FINGERPRINT_KEY = "trained_parameter_fingerprint"
ROUND = 0
ITERATION_LABEL = ""


@dataclass(frozen=True)
class BaseCheckpointPaths:
    cache_path: Path
    model_path: Path
    config_path: Path
    metadata_path: Path


def base_run_tag_from_train_count(num_train_trajectories: int) -> str:
    return make_run_tag(
        uq_method=UQ_METHOD_EPINET,
        run_tag_suffix=f"ntrain{int(num_train_trajectories)}",
    )


def base_checkpoint_paths(models_dir: Path, *, num_train_trajectories: int) -> BaseCheckpointPaths:
    run_tag = base_run_tag_from_train_count(num_train_trajectories)
    models_dir = Path(models_dir)
    return BaseCheckpointPaths(
        cache_path=models_dir / f"{build_artifact_stem('data_cache', run_tag)}.npz",
        model_path=models_dir / f"{build_artifact_stem('base_model', run_tag)}.msgpack",
        config_path=models_dir / f"{build_artifact_stem('base_model_config', run_tag)}.npz",
        metadata_path=models_dir / f"{build_artifact_stem('base_metadata', run_tag)}.npz",
    )


def base_run_tag_from_model_dir(model_dir: Path) -> str:
    parent_name = Path(model_dir).parent.name
    match = re.fullmatch(r"(\d+)_train_traj", parent_name)
    if match is None:
        raise ValueError(
            "Cannot infer base checkpoint train count from model directory. "
            f"Expected parent like '<N>_train_traj', got {parent_name!r}."
        )
    return base_run_tag_from_train_count(int(match.group(1)))


def make_base_checkpoint_metadata(
    *,
    experiment_name: str,
    base_config: Any,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    stats: Mapping[str, Any],
    template_params: Any,
    trained_params: Any | None = None,
) -> dict[str, np.ndarray]:
    metadata = {
        "base_metadata_version": np.array(BASE_CHECKPOINT_METADATA_VERSION, dtype=np.int64),
        "experiment_name": np.array(str(experiment_name)),
        "train_idx": np.asarray(train_idx, dtype=np.int64),
        "val_idx": np.asarray(val_idx, dtype=np.int64),
        "test_idx": np.asarray(test_idx, dtype=np.int64),
        "stats_fingerprint": _fingerprint_stats(stats),
        "initialized_template_fingerprint": array_tree_fingerprint(template_params),
    }
    for field_name, value in _base_config_items(base_config).items():
        metadata[f"base_config_{field_name}"] = np.asarray(value)
    if trained_params is not None:
        metadata[TRAINED_PARAMETER_FINGERPRINT_KEY] = array_tree_fingerprint(trained_params)
    return metadata


def save_base_checkpoint_metadata(path: str | Path, metadata: Mapping[str, np.ndarray]) -> None:
    metadata_path = Path(path)
    if TRAINED_PARAMETER_FINGERPRINT_KEY not in metadata:
        raise ValueError(
            f"Base checkpoint metadata must include {TRAINED_PARAMETER_FINGERPRINT_KEY!r}."
        )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(metadata_path, **{key: np.asarray(value) for key, value in metadata.items()})


def load_matching_base_checkpoint(
    *,
    checkpoint_path: str | Path,
    metadata_path: str | Path,
    template_params: Any,
    expected_metadata: Mapping[str, np.ndarray],
) -> Any | None:
    checkpoint_path = Path(checkpoint_path)
    metadata_path = Path(metadata_path)
    if not checkpoint_path.exists() or not metadata_path.exists():
        return None

    with np.load(metadata_path, allow_pickle=False) as data:
        if not matches_npz_metadata(data, expected_metadata):
            return None
        if TRAINED_PARAMETER_FINGERPRINT_KEY not in data.files:
            return None
        saved_parameter_fingerprint = np.asarray(data[TRAINED_PARAMETER_FINGERPRINT_KEY])

    loaded_params = serialization.from_bytes(template_params, checkpoint_path.read_bytes())
    loaded_parameter_fingerprint = array_tree_fingerprint(loaded_params)
    if not np.array_equal(loaded_parameter_fingerprint, saved_parameter_fingerprint):
        return None
    return loaded_params


def _base_config_items(base_config: Any) -> dict[str, Any]:
    if is_dataclass(base_config):
        return asdict(base_config)
    if isinstance(base_config, Mapping):
        return dict(base_config)
    if hasattr(base_config, "__dict__"):
        return dict(vars(base_config))
    raise TypeError(f"Unsupported base config type: {type(base_config)!r}")


def _fingerprint_stats(stats: Mapping[str, Any]) -> np.ndarray:
    return array_tree_fingerprint(
        {
            key: value
            for key, value in sorted(stats.items())
            if not key.endswith("_jnp")
            and not key.endswith("_broadcast")
            and not key.endswith("_broadcast_internal")
        }
    )


@dataclass(frozen=True)
class RunCheckpoint:
    directory: Path
    tag: str
    config: Any
    seconds: float | None = None

    @property
    def path(self) -> Path:
        return self.directory / f"{self.tag}_training.json"

    @property
    def backbone(self) -> BaseCheckpointPaths:
        return base_checkpoint_paths(self.directory, num_train_trajectories=self.config.base.num_train_trajectories)

    def artifact(self, kind: str, extension: str, *parts: str) -> Path:
        return self.directory / f"{build_artifact_stem(kind, self.tag, *parts)}{extension}"

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)

    def write(self, seconds: float) -> None:
        write_json(self.path, {"config": asdict(self.config), "training_seconds": seconds})

    def read(self, *, samples: int | None, calibrate: bool, alpha: float | None) -> RunCheckpoint:
        record = json.loads(self.path.read_text())
        config = replace(self.config, **{
            name: replace(getattr(self.config, name), **values)
            for name, values in record["config"].items()
        })
        if samples is not None:
            config = replace(config, benchmark=replace(config.benchmark, uq_num_samples=samples))
        if calibrate or alpha is not None:
            cp_std = replace(
                config.cp_std,
                enabled=config.cp_std.enabled or calibrate,
                alpha=config.cp_std.alpha if alpha is None else alpha,
            )
            config = replace(config, cp_std=cp_std)
        return replace(self, config=config, seconds=record["training_seconds"])
