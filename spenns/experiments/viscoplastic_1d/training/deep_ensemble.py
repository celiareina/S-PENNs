from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp

from spenns.numerics.random_seeds import seed_manifest
from spenns.uq.artifacts import build_artifact_stem, resolve_iteration_suffix
from spenns.experiments.viscoplastic_1d.config import Config
from spenns.experiments.viscoplastic_1d.data.trajectory import TrajectoryDataset
from spenns.experiments.viscoplastic_1d.evaluation.rollout import make_rollout_with_epistemic_predictor
from .backbone import build_model_from_stats, train_base


@dataclass(frozen=True)
class EnsembleMemberState:
    member_index: int
    seed: int
    hidden_dim: int
    train_idx: np.ndarray
    params: Any
    stats: dict
    model_out_path: Path
    cache_path: Path
    base_model_config_path: Path
    train_elapsed_sec: float


@dataclass(frozen=True)
class DeepEnsembleState:
    members: tuple[EnsembleMemberState, ...]
    config: Config
    training_metrics: dict


def _make_member_seed(
    *,
    base_seed: int,
    member_seed_stride: int,
    iteration: int,
    member_index: int,
) -> int:
    return int(base_seed + member_seed_stride * (int(iteration) + 1) + int(member_index))


def _resolve_member_hidden_dim_cycle(
    *,
    configured_hidden_dims: tuple[int, ...],
    fallback_hidden_dim: int,
) -> tuple[int, ...]:
    dims = tuple(int(value) for value in configured_hidden_dims)
    if len(dims) == 0:
        dims = (int(fallback_hidden_dim),)

    for value in dims:
        if value < 1:
            raise ValueError(f"All ensemble hidden dims must be >= 1. Got {value}.")
    return dims


def _pick_member_hidden_dim(*, hidden_dim_cycle: tuple[int, ...], member_index: int) -> int:
    return int(hidden_dim_cycle[int(member_index) % len(hidden_dim_cycle)])


def _format_member_progress_desc(
    *,
    member_index: int,
    num_members: int,
    member_seed: int,
    member_hidden_dim: int,
) -> str:
    return (
        f"Member {int(member_index) + 1}/{int(num_members)} "
        f"[randseed={int(member_seed)}, hidden_dims={int(member_hidden_dim)}]"
    )


def sample_train_indices(
    train_idx: np.ndarray,
    *,
    seed: int,
    fraction: float,
) -> np.ndarray:
    train_idx = np.asarray(train_idx, dtype=np.int64)
    if train_idx.size < 1:
        raise ValueError("train_idx must be non-empty for subset sampling.")
    if not np.isfinite(fraction) or fraction <= 0.0:
        raise ValueError(f"fraction must be finite and > 0. Got {fraction}.")

    sample_count = max(1, int(round(float(fraction) * float(train_idx.size))))
    sample_count = min(sample_count, int(train_idx.size))
    rng = np.random.default_rng(int(seed))
    sampled = rng.choice(train_idx, size=sample_count, replace=False)
    return np.asarray(sampled, dtype=np.int64)


def train_deep_ensemble(
    *,
    dataset: TrajectoryDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    iteration: int,
    iteration_label: str | None = None,
    run_tag: str,
    models_dir: Path,
    results_dir: Path,
    config: Config,
) -> DeepEnsembleState:
    ensemble_cfg = config.ensemble
    num_members = int(ensemble_cfg.num_members)
    if num_members < 1:
        raise ValueError(f"ensemble.num_members must be >= 1. Got {num_members}.")
    hidden_dim_cycle = _resolve_member_hidden_dim_cycle(
        configured_hidden_dims=tuple(getattr(ensemble_cfg, "member_hidden_dims", ())),
        fallback_hidden_dim=int(config.base.hidden_dim),
    )

    members: list[EnsembleMemberState] = []
    member_train_sizes: list[int] = []
    member_seeds: list[int] = []
    member_hidden_dims: list[int] = []
    train_elapsed_total = 0.0
    artifact_suffix = resolve_iteration_suffix(iteration=iteration, iteration_label=iteration_label)

    for member_idx in range(num_members):
        member_seed = _make_member_seed(
            base_seed=int(config.base.seed),
            member_seed_stride=int(ensemble_cfg.member_seed_stride),
            iteration=int(iteration),
            member_index=int(member_idx),
        )
        member_hidden_dim = _pick_member_hidden_dim(
            hidden_dim_cycle=hidden_dim_cycle,
            member_index=member_idx,
        )
        member_train_idx = sample_train_indices(
            np.asarray(train_idx, dtype=np.int64),
            seed=member_seed,
            fraction=float(ensemble_cfg.member_data_fraction),
        )
        member_progress_desc = _format_member_progress_desc(
            member_index=member_idx,
            num_members=num_members,
            member_seed=member_seed,
            member_hidden_dim=member_hidden_dim,
        )

        member_config = replace(
            config,
            base=replace(config.base, seed=member_seed, hidden_dim=member_hidden_dim),
        )
        model_out_path = models_dir / f"{build_artifact_stem('base_model', run_tag, f'member{member_idx}', suffix=artifact_suffix)}.msgpack"
        cache_path = models_dir / f"{build_artifact_stem('data_cache', run_tag, f'member{member_idx}', suffix=artifact_suffix)}.npz"
        base_model_config_path = models_dir / f"{build_artifact_stem('base_model_config', run_tag, f'member{member_idx}')}.npz"

        t0 = time.perf_counter()
        train_outputs = train_base(
            dataset=dataset,
            train_idx=member_train_idx,
            val_idx=np.asarray(val_idx, dtype=np.int64),
            test_idx=np.asarray(test_idx, dtype=np.int64),
            cache_path=cache_path,
            model_out_path=model_out_path,
            base_model_config_path=base_model_config_path,
            results_dir=results_dir / f"member{member_idx}",
            config=member_config,
            progress_desc=member_progress_desc,
        )
        elapsed = float(time.perf_counter() - t0)
        train_elapsed_total += elapsed

        member_state = EnsembleMemberState(
            member_index=int(member_idx),
            seed=int(member_seed),
            hidden_dim=int(member_hidden_dim),
            train_idx=member_train_idx,
            params=train_outputs.params,
            stats=train_outputs.stats,
            model_out_path=model_out_path,
            cache_path=cache_path,
            base_model_config_path=base_model_config_path,
            train_elapsed_sec=elapsed,
        )
        members.append(member_state)
        member_train_sizes.append(int(member_train_idx.size))
        member_seeds.append(int(member_seed))
        member_hidden_dims.append(int(member_hidden_dim))

        np.savez(
            models_dir / f"{build_artifact_stem('ensemble_member', run_tag, f'member{member_idx}', suffix=artifact_suffix)}.npz",
            member_index=np.array(member_idx, dtype=np.int64),
            seed=np.array(member_seed, dtype=np.int64),
            hidden_dim=np.array(member_hidden_dim, dtype=np.int64),
            train_idx=member_train_idx.astype(np.int64),
            val_idx=np.asarray(val_idx, dtype=np.int64),
            test_idx=np.asarray(test_idx, dtype=np.int64),
            train_elapsed_sec=np.array(elapsed, dtype=np.float32),
            **seed_manifest(
                base_seed=int(config.base.seed),
                epinet_seed=int(config.epinet.seed),
                split_seed=int(config.reproducibility.split_seed),
                iteration=int(iteration),
            ),
        )

    member_train_idx_matrix = np.stack([m.train_idx for m in members], axis=0)
    np.savez(
        models_dir / f"{build_artifact_stem('ensemble_state', run_tag, suffix=artifact_suffix)}.npz",
        num_members=np.array(num_members, dtype=np.int64),
        member_seeds=np.asarray(member_seeds, dtype=np.int64),
        member_hidden_dims=np.asarray(member_hidden_dims, dtype=np.int64),
        member_train_sizes=np.asarray(member_train_sizes, dtype=np.int64),
        member_train_indices=member_train_idx_matrix.astype(np.int64),
        train_elapsed_total=np.array(train_elapsed_total, dtype=np.float32),
        **seed_manifest(
            base_seed=int(config.base.seed),
            epinet_seed=int(config.epinet.seed),
            split_seed=int(config.reproducibility.split_seed),
            iteration=int(iteration),
            train_idx=np.asarray(train_idx, dtype=np.int64),
            val_idx=np.asarray(val_idx, dtype=np.int64),
            test_idx=np.asarray(test_idx, dtype=np.int64),
        ),
    )

    return DeepEnsembleState(
        members=tuple(members),
        config=config,
        training_metrics={
            "num_members": int(num_members),
            "uq_train_elapsed_sec": float(train_elapsed_total),
            "member_hidden_dims": np.asarray(member_hidden_dims, dtype=np.int64),
            "member_train_elapsed_sec": np.asarray(
                [m.train_elapsed_sec for m in members], dtype=np.float32
            ),
        },
    )


def _make_member_rollout_batched_fn(
    member_state: EnsembleMemberState,
    *,
    config: Config,
):
    stats = member_state.stats
    dtype = stats["stencil_mean_jnp"].dtype
    member_base_cfg = replace(config.base, hidden_dim=int(member_state.hidden_dim))
    model = build_model_from_stats(member_base_cfg, stats, dtype)
    params = member_state.params
    dummy_epi = jnp.zeros((1,), dtype=dtype)

    def _predict_scaled_rates_with_epi(z_stencil_norm, cell_norm, _epi_vec):
        pred_nodes, pred_cells = model.apply(
            {"params": params},
            z_stencil_norm[None, ...],
            cell_norm[None, ...],
        )
        return pred_nodes[0, :, 1], pred_cells[0]

    rollout_single = make_rollout_with_epistemic_predictor(
        stats=stats,
        integration_scheme=config.base.integration_scheme,
        predict_scaled_rates_with_epi=_predict_scaled_rates_with_epi,
    )

    def _rollout_over_references(reference_batch):
        return jax.vmap(lambda ref: rollout_single(ref, dummy_epi), in_axes=0, out_axes=0)(
            reference_batch
        )

    return jax.jit(_rollout_over_references)


def rollout_ensemble_reference_trajectories(
    ensemble_state: DeepEnsembleState,
    reference_trajectories: np.ndarray | jnp.ndarray,
) -> np.ndarray:
    references_np = np.asarray(reference_trajectories)
    if references_np.ndim == 2:
        references_np = references_np[None, ...]
    if references_np.ndim != 3:
        raise ValueError(
            "reference_trajectories must have shape (N, T, D) or (T, D). "
            f"Got shape={references_np.shape}."
        )
    if len(ensemble_state.members) < 1:
        raise ValueError("DeepEnsembleState must contain at least one member.")

    member_rollouts = []
    for member in ensemble_state.members:
        refs_jnp = jnp.asarray(references_np, dtype=member.stats["stencil_mean_jnp"].dtype)
        rollout_fn = _make_member_rollout_batched_fn(member, config=ensemble_state.config)
        rollouts = rollout_fn(refs_jnp)
        rollouts = jax.block_until_ready(rollouts)
        member_rollouts.append(np.asarray(rollouts))

    # (M, N, T, D) -> (N, M, T, D)
    stacked = np.stack(member_rollouts, axis=0)
    return np.transpose(stacked, (1, 0, 2, 3))
