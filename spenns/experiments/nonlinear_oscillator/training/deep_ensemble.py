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
from spenns.experiments.nonlinear_oscillator.config import Config
from spenns.experiments.nonlinear_oscillator.models.GENERIC import GENERIC
from .backbone import train_base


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
    train_zmean_stacked: jnp.ndarray
    train_zstd_stacked: jnp.ndarray
    train_zdot_std_stacked: jnp.ndarray
    dt_jnp: jnp.ndarray
    dimension: int
    config: Config
    training_metrics: dict


def _make_member_seed(*, base_seed: int, member_seed_stride: int, iteration: int, member_index: int) -> int:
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


def compute_ensemble_disagreement_from_rollouts(
    rollouts: np.ndarray | jnp.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-candidate committee disagreement statistics from rollouts.

    Args:
      rollouts: shape (N, M, T, D)
        N = number of candidates, M = committee size.

    Returns:
      uncertainty_mean: shape (N,), mean disagreement over members.
      uncertainty_std: shape (N,), std disagreement over members.
      score: shape (N,), acquisition score (same as uncertainty_mean).
    """
    rollouts_arr = np.asarray(rollouts, dtype=np.float32)
    if rollouts_arr.ndim != 4:
        raise ValueError(
            "rollouts must have shape (N, M, T, D). "
            f"Got shape={rollouts_arr.shape}."
        )
    if rollouts_arr.shape[1] < 1:
        raise ValueError("rollouts must include at least one committee member.")

    mean_rollout = np.mean(rollouts_arr, axis=1, keepdims=True)
    sq = np.square(rollouts_arr - mean_rollout)
    per_member = np.mean(sq, axis=(2, 3))
    uncertainty_mean = np.mean(per_member, axis=1)
    uncertainty_std = np.std(per_member, axis=1)
    score = uncertainty_mean.copy()
    return uncertainty_mean, uncertainty_std, score


def train_deep_ensemble(
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    iteration: int,
    iteration_label: str | None = None,
    run_tag: str,
    models_dir: Path,
    results_dir: Path,
    config: Config,
    raw_data: list[str],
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
    mean_list = []
    std_list = []
    zdot_std_list = []
    member_train_sizes = []
    member_seeds = []
    member_hidden_dims = []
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
            train_idx=member_train_idx,
            val_idx=np.asarray(val_idx, dtype=np.int64),
            test_idx=np.asarray(test_idx, dtype=np.int64),
            cache_path=cache_path,
            model_out_path=model_out_path,
            base_model_config_path=base_model_config_path,
            results_dir=results_dir,
            config=member_config,
            raw_data=raw_data,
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

        mean_list.append(jnp.asarray(train_outputs.stats["mean_jnp"]))
        std_list.append(jnp.asarray(train_outputs.stats["std_jnp"]))
        zdot_std_list.append(jnp.asarray(train_outputs.stats["zdot_std_jnp"]))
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

    train_zmean_stacked = jnp.stack(mean_list, axis=0)
    train_zstd_stacked = jnp.stack(std_list, axis=0)
    train_zdot_std_stacked = jnp.stack(zdot_std_list, axis=0)
    dt_jnp = jnp.asarray(members[0].stats["dt_jnp"])
    dimension = int(train_zmean_stacked.shape[-1])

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
        train_zmean_stacked=train_zmean_stacked,
        train_zstd_stacked=train_zstd_stacked,
        train_zdot_std_stacked=train_zdot_std_stacked,
        dt_jnp=dt_jnp,
        dimension=dimension,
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


def _build_member_dynamics_predictor_specs(ensemble_state: DeepEnsembleState):
    specs = []
    for member in ensemble_state.members:
        member_dtype = jnp.asarray(member.stats["mean_jnp"]).dtype
        model = GENERIC(
            dimension=int(ensemble_state.dimension),
            ham_hidden_dim=int(member.hidden_dim),
            ham_hidden_layers=ensemble_state.config.base.ham_hidden_layers,
            poisson_hidden_dim=int(member.hidden_dim),
            poisson_hidden_layers=ensemble_state.config.base.poisson_hidden_layers,
            entropy_hidden_dim=int(member.hidden_dim),
            entropy_blocks=ensemble_state.config.base.entropy_blocks,
            dissipation_hidden_dim=int(member.hidden_dim),
            dtype=member_dtype,
        )
        specs.append(
            (
                model,
                member.params,
                jnp.asarray(member.stats["mean_jnp"], dtype=member_dtype),
                jnp.asarray(member.stats["std_jnp"], dtype=member_dtype),
                jnp.asarray(member.stats["zdot_std_jnp"], dtype=member_dtype),
            )
        )
    return tuple(specs)


def make_ensemble_rollout_fn(
    ensemble_state: DeepEnsembleState,
    *,
    num_steps: int,
):
    num_steps = int(num_steps)
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")

    num_members = int(len(ensemble_state.members))
    dt = jnp.asarray(ensemble_state.dt_jnp)
    dtype = ensemble_state.train_zmean_stacked.dtype
    predictor_specs = _build_member_dynamics_predictor_specs(ensemble_state)

    def _predict_members(z_members_phys):
        # z_members_phys: (M, D), one row per ensemble member.
        pred_members = []
        for member_idx, (model, params, zmean, zstd, zdot_std) in enumerate(predictor_specs):
            z_member = jnp.asarray(z_members_phys[member_idx], dtype=zmean.dtype)
            z_norm = (z_member - zmean) / zstd
            pred_scaled = model.apply({"params": params}, z_norm.reshape(1, 1, -1))
            pred_members.append(pred_scaled[0, 0, :] * zdot_std)
        return jnp.stack(pred_members, axis=0)

    scheme = str(ensemble_state.config.base.integration_scheme).strip().lower()
    if scheme == "velocity_verlet":
        raise ValueError(
            "integration_scheme='velocity_verlet' has been removed. "
            "Use integration_scheme='verlet' instead."
        )

    def _forward_euler_step(z_members):
        return z_members + dt * _predict_members(z_members)

    def _verlet_step(z_members):
        state_dim = int(z_members.shape[-1])
        if (state_dim - 1) % 2 != 0:
            raise ValueError(
                f"Verlet scheme expects state_dim = 2*N + 1, received {state_dim}."
            )
        n_dof = (state_dim - 1) // 2

        z_dot_t = _predict_members(z_members)
        q_t = z_members[:, :n_dof]
        p_t = z_members[:, n_dof : 2 * n_dof]
        e_t = z_members[:, 2 * n_dof :]

        dp_t = z_dot_t[:, n_dof : 2 * n_dof]
        de_t = z_dot_t[:, 2 * n_dof :]

        p_mid = p_t + 0.5 * dt * dp_t
        e_mid = e_t + 0.5 * dt * de_t

        state_mid_p = jnp.concatenate([q_t, p_mid, e_mid], axis=-1)
        z_dot_mid = _predict_members(state_mid_p)
        dq_mid = z_dot_mid[:, :n_dof]
        q_next = q_t + dt * dq_mid

        state_mid_q = jnp.concatenate([q_next, p_mid, e_mid], axis=-1)
        z_dot_next = _predict_members(state_mid_q)
        dp_next = z_dot_next[:, n_dof : 2 * n_dof]
        de_next = z_dot_next[:, 2 * n_dof :]

        p_next = p_mid + 0.5 * dt * dp_next
        e_next = e_mid + 0.5 * dt * de_next

        return jnp.concatenate([q_next, p_next, e_next], axis=-1)

    def _implicit_midpoint_step(z_members):
        z_guess = z_members + dt * _predict_members(z_members)

        def fixed_point_body(_, guess):
            z_mid = 0.5 * (z_members + guess)
            return z_members + dt * _predict_members(z_mid)

        return jax.lax.fori_loop(0, 6, fixed_point_body, z_guess)

    def _rk4_step(z_members):
        k1 = _predict_members(z_members)
        k2 = _predict_members(z_members + 0.5 * dt * k1)
        k3 = _predict_members(z_members + 0.5 * dt * k2)
        k4 = _predict_members(z_members + dt * k3)
        return z_members + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    if scheme == "forward_euler":
        step_fn = _forward_euler_step
    elif scheme == "verlet":
        step_fn = _verlet_step
    elif scheme == "implicit_midpoint":
        step_fn = _implicit_midpoint_step
    elif scheme == "rk4":
        step_fn = _rk4_step
    else:
        raise ValueError(f"Unknown integration scheme: {scheme}")

    def rollout_single(initial_state):
        z0 = jnp.asarray(initial_state, dtype=dtype)
        z_members = jnp.repeat(z0[None, :], repeats=num_members, axis=0)
        if num_steps == 1:
            return z_members[None, ...]

        transitions = num_steps - 1

        def body(carry, _):
            z_next = step_fn(carry)
            return z_next, z_next

        _, states = jax.lax.scan(body, z_members, jnp.arange(transitions))
        return jnp.concatenate([z_members[None, ...], states], axis=0)

    return jax.jit(rollout_single)
