"""Evaluate a frozen chemical motor model on its saved trajectory split."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import DATA_DIR, enforce_gpu0_only_environment, get_config, verify_runtime

enforce_gpu0_only_environment("0")

import flax.linen as nn
from flax.serialization import msgpack_restore
import jax
import jax.numpy as jnp
import numpy as np

from . import trajectory_data as data

ROOT = Path(__file__).resolve().parents[3]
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
    from .training import epinet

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
        dims={"B_MATRIX_SHAPE": (dimension,) * 3}, training_metrics={})


def load_predictor(method, distribution):
    config = get_config()
    count = config.base.num_train_trajectories
    dataset = data.TrajectoryDataset(data.load_raw_trajectories(DATA_DIR), np.float32)
    directory = CHECKPOINTS / method
    tag = f"{method}_ntrain{count}"
    config = replace(config, cp_std=replace(config.cp_std, enabled=(method == "spenns")))
    if method == "deep_ensemble":
        from .evaluation.deep_ensemble import run_ensemble_uq_evaluation as evaluate
        from .training.deep_ensemble import DeepEnsembleState, EnsembleMemberState

        members = []
        for index in range(config.ensemble.num_members):
            suffix = f"{tag}_member{index}"
            cache_path = directory / f"cache_{suffix}.npz"
            model_path = directory / f"base_{suffix}.msgpack"
            cache = data.load_split_cache(cache_path)
            stats = statistics(cache)
            with np.load(directory / f"ensemble_member_{suffix}.npz", allow_pickle=False) as saved:
                members.append(EnsembleMemberState(index, int(saved["seed"]), int(saved["hidden_dim"]),
                    cache.train_idx, load_parameters(model_path), stats, model_path, cache_path,
                    directory / f"base_config_{suffix}.npz", float(saved["train_elapsed_sec"])))

        def stack(key):
            return jnp.stack([member.stats[key] for member in members])

        state = DeepEnsembleState(
            tuple(members), stack("mean_jnp"), stack("std_jnp"), stack("zdot_std_jnp"),
            members[0].stats["dt_jnp"], dataset.dimension, config, {})
        stats = members[0].stats
        cache = data.load_split_cache(members[0].cache_path)
    else:
        cache = data.load_split_cache(directory / f"cache_{tag}.npz")
        stats = statistics(cache)
        if method == "spenns":
            from .evaluation.epinet import run_epinet_uq_evaluation as evaluate

            tag += "_" + distribution
            checkpoint = msgpack_restore((directory / f"{tag}.msgpack").read_bytes())
            saved = checkpoint["config"]
            ep = replace(config.epinet, **{k: saved[k] for k in
                ("epinet_dim", "epistemic_idx_dim", "epistemic_idx_distribution", "prior_scaler", "use_zero_init_for_learnable")})
            config = replace(config, epinet=ep)
            base = load_parameters(directory / f"base_spenns_ntrain{count}.msgpack")
            state = restore_epinet(config, stats, base, checkpoint)
        else:
            from .evaluation.mc_dropout import run_mc_dropout_uq_evaluation as evaluate
            from .models.GENERIC import GENERIC
            from .training.mc_dropout import MCDropoutState

            options = json.loads((directory / "inference.json").read_text())["model"]
            config = replace(config, mc_dropout=replace(config.mc_dropout, dropout_rate=options["dropout_rate"]))
            with np.load(directory / f"base_config_{tag}.npz", allow_pickle=False) as saved:
                architecture = {key: int(saved[key]) for key in saved.files if key.endswith(("_dim", "_layers", "_blocks"))}
            model = GENERIC(
                dimension=dataset.dimension, **architecture, **options, dtype=jnp.float32)
            state = MCDropoutState(model, load_parameters(directory / f"mc_dropout_model_ntrain{count}.msgpack"),
                cache, stats, config, dataset.dimension, {})
    stats["raw"] = dict(train_idx=cache.train_idx, val_idx=cache.val_idx, test_idx=cache.test_idx,
                        val_z=dataset.z[cache.val_idx], test_z=dataset.z[cache.test_idx])
    return tag, state, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="spenns", choices=("spenns", "mc_dropout", "deep_ensemble"))
    parser.add_argument("--distribution", default="half_normal", choices=("half_normal", "uniform", "exponential"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify_runtime()
    tag, state, evaluate = load_predictor(args.method, args.distribution)
    output = args.output or REPLAY_DIR / tag
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty evaluation directory: {output}")
    # Replay the Threefry setting recorded with the dropout checkpoint.
    if args.method == "mc_dropout":
        inference = CHECKPOINTS / args.method / "inference.json"
        partitionable = json.loads(inference.read_text())["threefry_partitionable"]
    else:
        partitionable = jax.config.jax_threefry_partitionable
    with jax.threefry_partitionable(partitionable):
        evaluate(state, results_dir=output, iteration=0, iteration_label="", strategy=tag,
                 num_samples=state.config.benchmark.uq_num_samples)
    print(output)


if __name__ == "__main__":
    main()
