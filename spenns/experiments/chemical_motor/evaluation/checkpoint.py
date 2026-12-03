"""Evaluate a frozen chemical motor model on its saved trajectory split."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from ..config import DATA_DIR, enforce_gpu0_only_environment, get_config, verify_runtime

enforce_gpu0_only_environment("0")

import flax.linen as nn
from flax.serialization import msgpack_restore
import jax
import jax.numpy as jnp
import numpy as np

from ..data import trajectory as data

from spenns.uq.checkpoints import (
    ITERATION_LABEL,
    ROUND,
    RunCheckpoint,
)
from spenns.numerics.random_seeds import seed_manifest
from spenns.uq.artifacts import (
    UQ_METHOD_DEEP_ENSEMBLE,
    UQ_METHOD_EPINET,
    UQ_METHOD_MC_DROPOUT,
    append_log,
    build_artifact_stem,
)
from spenns.uq.scoring import FORECAST_TIME_START_IDX

from ..training.epinet import make_epinet_predict_fn
from .backbone import run_base_evaluation
from .deep_ensemble import run_ensemble_uq_evaluation
from .epinet import run_epinet_uq_evaluation
from .mc_dropout import run_mc_dropout_uq_evaluation
FIRST_TEST_TRAJECTORY_INDEX = 0

ROOT = Path(__file__).resolve().parents[4]
CHECKPOINTS = ROOT / "checkpoints" / "chemical_motor"
REPLAY_DIR = ROOT / "artifacts" / "replay" / "chemical_motor"


def validate_parameters(params) -> None:
    for leaf in jax.tree_util.tree_leaves(params):
        array = np.asarray(leaf)
        if array.dtype != np.float32 or not np.all(np.isfinite(array)):
            raise ValueError("Model parameters must be finite float32 arrays.")


def load_parameters(path):
    values = msgpack_restore(path.read_bytes())
    validate_parameters(values)
    return jax.device_put(values)


def statistics(cache):
    stats = {}
    for field, values in (("mean", cache.z_mean), ("std", cache.z_std),
                          ("zdot_std", cache.zdot_std), ("dt", cache.dt)):
        stats[field + "_np"] = np.asarray(values, dtype=np.float32)
        stats[field + "_jnp"] = jnp.asarray(stats[field + "_np"])
    return stats


def restore_epinet(config, stats, base, checkpoint):
    from ..training import epinet

    saved = checkpoint["config"]
    dimension = int(saved["DIMENSION"])
    ep = config.epinet
    width = config.base.hidden_dim
    layers = (ep.epinet_dim,) * 2
    skew = dimension * (dimension - 1) // 2
    init = nn.initializers.glorot_normal()
    output_init = nn.initializers.zeros if ep.use_zero_init_for_learnable else init

    def prior(outputs):
        return epinet.PriorNet(dimension + width, layers, outputs, kernel_init=init)

    def learnable(outputs):
        return epinet.LearnableNet(
            dimension + width, ep.epistemic_idx_dim, layers, outputs, kernel_init=init, output_init=output_init
        )

    def potential(initializer):
        return epinet.PartialInputConvexPotential(
            convex_input_dim=dimension, non_convex_input_dim=int(saved["XI_EPINET_NONCONVEX_DIM"]),
            hidden_dim=ep.epinet_dim, convexity="convex", normalize_at_origin=True, output_init=initializer)

    model = epinet.EpinetGENERIC(dimension=dimension, output_std=stats["zdot_std_np"],
        ham_hidden_dim=width, ham_hidden_layers=config.base.ham_hidden_layers,
        poisson_hidden_dim=width, poisson_hidden_layers=config.base.poisson_hidden_layers,
        entropy_hidden_dim=width, entropy_blocks=config.base.entropy_blocks,
        dissipation_hidden_dim=width, dtype=jnp.float32)
    for name in ("learnable_params", "prior_params"):
        validate_parameters(checkpoint[name])
    for name, key in (("train_zmean", "mean_np"), ("train_zstd", "std_np")):
        np.testing.assert_array_equal(checkpoint["normalization"][name], stats[key])
    return epinet.EpinetState(model=model, base_model_params=base,
        learnable_params=jax.device_put(checkpoint["learnable_params"]), prior_params=jax.device_put(checkpoint["prior_params"]),
        config=config, stats=stats, dimension=dimension, skew_basis=epinet.build_skew_basis(dimension, jnp.float32),
        train_zmean_jnp=stats["mean_jnp"], train_zstd_jnp=stats["std_jnp"],
        train_zdot_scale_jnp=stats["zdot_std_jnp"], dt_jnp=stats["dt_jnp"],
        energy_prior_net=prior(1), poisson_prior_net=prior(skew), entropy_prior_net=prior(1),
        entropy_learnable_net=learnable(1), xi_prior_net=potential(init), xi_learnable_net=potential(output_init),
        learnable_net_E=learnable(1), learnable_net_L=learnable(skew),
        b_prior_net=epinet.build_global_b_prior_head(ep.epistemic_idx_dim, dimension**3),
        learnable_net_B=epinet.build_global_b_learnable_head(ep.epistemic_idx_dim, dimension**3, kernel_init=output_init),
        dims={"B_MATRIX_SHAPE": (dimension,) * 3}, training_metrics=checkpoint["training"])


def load_predictor(method, distribution, *, run: RunCheckpoint | None = None):
    config = get_config() if run is None else run.config
    count = config.base.num_train_trajectories
    dataset = data.TrajectoryDataset(data.load_raw_trajectories(DATA_DIR), np.float32)
    if run is None:
        directory = CHECKPOINTS / method
        tag = f"{method}_ntrain{count}"
    else:
        directory, tag = run.directory, run.tag
    if run is None:
        config = replace(config, cp_std=replace(config.cp_std, enabled=(method == "spenns")))
    if method == "deep_ensemble":
        from .deep_ensemble import run_ensemble_uq_evaluation as evaluate
        from ..training.deep_ensemble import DeepEnsembleState, EnsembleMemberState

        members = []
        for index in range(config.ensemble.num_members):
            member = f"member{index}"
            if run is None:
                suffix = f"{tag}_{member}"
                cache_path = directory / f"cache_{suffix}.npz"
                model_path = directory / f"base_{suffix}.msgpack"
                config_path = directory / f"base_config_{suffix}.npz"
                metadata_path = directory / f"ensemble_member_{suffix}.npz"
            else:
                cache_path = run.artifact("data_cache", ".npz", member)
                model_path = run.artifact("base_model", ".msgpack", member)
                config_path = run.artifact("base_model_config", ".npz", member)
                metadata_path = run.artifact("ensemble_member", ".npz", member)
            cache = data.load_split_cache(cache_path)
            stats = statistics(cache)
            with np.load(metadata_path, allow_pickle=False) as saved:
                members.append(EnsembleMemberState(index, int(saved["seed"]), int(saved["hidden_dim"]),
                    cache.train_idx, load_parameters(model_path), stats, model_path, cache_path,
                    config_path, float(saved["train_elapsed_sec"])))

        def stack(key):
            return jnp.stack([member.stats[key] for member in members])

        state = DeepEnsembleState(
            tuple(members), stack("mean_jnp"), stack("std_jnp"), stack("zdot_std_jnp"),
            members[0].stats["dt_jnp"], dataset.dimension, config, {})
        stats = members[0].stats
        cache = data.load_split_cache(members[0].cache_path)
    else:
        if run is None:
            cache_path = directory / f"cache_{tag}.npz"
        elif method == "spenns":
            cache_path = run.backbone.cache_path
        else:
            cache_path = run.artifact("data_cache", ".npz")
        cache = data.load_split_cache(cache_path)
        stats = statistics(cache)
        if method == "spenns":
            from .epinet import run_epinet_uq_evaluation as evaluate

            if run is None:
                tag += "_" + distribution
                checkpoint_path = directory / f"{tag}.msgpack"
                backbone = directory / f"base_spenns_ntrain{count}.msgpack"
            else:
                checkpoint_path = run.artifact("epinet", ".msgpack")
                backbone = run.backbone.model_path
            checkpoint = msgpack_restore(checkpoint_path.read_bytes())
            saved = checkpoint["config"]
            ep = replace(config.epinet, **{k: saved[k] for k in
                ("epinet_dim", "epistemic_idx_dim", "epistemic_idx_distribution", "prior_scaler", "use_zero_init_for_learnable")})
            config = replace(config, epinet=ep)
            base = load_parameters(backbone)
            state = restore_epinet(config, stats, base, checkpoint)
        else:
            from .mc_dropout import run_mc_dropout_uq_evaluation as evaluate
            from ..models.GENERIC import GENERIC
            from ..training.mc_dropout import MCDropoutState

            if run is None:
                options = json.loads((directory / "inference.json").read_text())["model"]
                config = replace(config, mc_dropout=replace(config.mc_dropout, dropout_rate=options["dropout_rate"]))
                config_path = directory / f"base_config_{tag}.npz"
                model_path = directory / f"mc_dropout_model_ntrain{count}.msgpack"
            else:
                options = {"dropout_rate": config.mc_dropout.dropout_rate}
                config_path = run.artifact("base_model_config", ".npz")
                model_path = run.artifact("mc_dropout_model", ".msgpack")
            with np.load(config_path, allow_pickle=False) as saved:
                architecture = {key: int(saved[key]) for key in saved.files if key.endswith(("_dim", "_layers", "_blocks"))}
            model = GENERIC(
                dimension=dataset.dimension, **architecture, **options, dtype=jnp.float32)
            state = MCDropoutState(model, load_parameters(model_path),
                cache, stats, config, dataset.dimension, {})
    stats["raw"] = dict(train_idx=cache.train_idx, val_idx=cache.val_idx, test_idx=cache.test_idx,
                        val_z=dataset.z[cache.val_idx], test_z=dataset.z[cache.test_idx])
    return tag, state, evaluate, cache


def _format_rl2e_values(rl2e) -> str:
    values = np.asarray(rl2e, dtype=np.float32).reshape(-1)
    return "[" + ", ".join(f"{value:.6e}" for value in values) + "]"


def effective_uq_num_samples(config) -> int:
    # Keep all stochastic UQ methods on a single, clamped sample-count source.
    return max(1, int(config.benchmark.uq_num_samples))


def evaluate_method(
    *,
    config,
    uq_method: str,
    run_tag: str,
    state,
    train_elapsed_sec: float,
    method_results_dir: Path,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict:
    uq_num_samples = effective_uq_num_samples(config)
    if uq_method == UQ_METHOD_EPINET:
        base_eval = run_base_evaluation(
            params=state.base_model_params,
            stats=state.stats,
            results_dir=method_results_dir,
            iteration=ROUND,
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

        uq_eval = run_epinet_uq_evaluation(
            state,
            results_dir=method_results_dir,
            iteration=ROUND,
            strategy=run_tag,
            num_samples=uq_num_samples,
            sample_index=FIRST_TEST_TRAJECTORY_INDEX,
            predict_fn=make_epinet_predict_fn(state),
            iteration_label=ITERATION_LABEL,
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
                state.training_metrics.get("epinet_degeneracy_value", float("nan"))
            ),
            "ensemble_member_count": np.nan,
            "mc_dropout_rate": np.nan,
        }
    elif uq_method == UQ_METHOD_DEEP_ENSEMBLE:
        uq_eval = run_ensemble_uq_evaluation(
            state,
            results_dir=method_results_dir,
            iteration=ROUND,
            strategy=run_tag,
            num_samples=1,
            sample_index=int(config.benchmark.eval_sample_index),
            iteration_label=ITERATION_LABEL,
            run_structure_diagnostics=True,
        )
        if uq_eval is None:
            raise RuntimeError("Deep ensemble evaluation returned None.")
        method_metrics = {
            "epinet_degeneracy": np.nan,
            "ensemble_member_count": int(len(state.members)),
            "mc_dropout_rate": np.nan,
        }
    elif uq_method == UQ_METHOD_MC_DROPOUT:
        uq_eval = run_mc_dropout_uq_evaluation(
            state,
            results_dir=method_results_dir,
            iteration=ROUND,
            strategy=run_tag,
            num_samples=uq_num_samples,
            sample_index=int(config.benchmark.eval_sample_index),
            iteration_label=ITERATION_LABEL,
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
            iteration=ROUND,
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




def restore_run(method: str, run: RunCheckpoint):
    _, state, _, cache = load_predictor(method, run.config.epinet.epistemic_idx_distribution, run=run)
    return state, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="spenns", choices=("spenns", "mc_dropout", "deep_ensemble"))
    parser.add_argument("--distribution", default="half_normal", choices=("half_normal", "uniform", "exponential"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate_released(args.method, args.distribution, output=args.output)


def evaluate_released(method: str, distribution: str, *, output: Path | None = None, samples: int | None = None):
    verify_runtime()
    tag, state, evaluate, _ = load_predictor(method, distribution)
    output = output or REPLAY_DIR / tag
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty evaluation directory: {output}")
    # Replay the Threefry setting recorded with the dropout checkpoint.
    if method == "mc_dropout":
        inference = CHECKPOINTS / method / "inference.json"
        partitionable = json.loads(inference.read_text())["threefry_partitionable"]
    else:
        partitionable = jax.config.jax_threefry_partitionable
    with jax.threefry_partitionable(partitionable):
        evaluate(state, results_dir=output, iteration=0, iteration_label="", strategy=tag,
                 num_samples=state.config.benchmark.uq_num_samples if samples is None else samples)
    print(output)


if __name__ == "__main__":
    main()
