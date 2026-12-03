"""Batched MC dropout rollout used by the matched-mesh evaluator."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .rollout import make_rollout_with_epistemic_predictor
from spenns.experiments.viscoplastic_1d.training.mc_dropout import MCDropoutState


def _make_rollout_fn(
    mc_state: MCDropoutState,
):
    stats = mc_state.stats
    model = mc_state.model
    params = mc_state.params

    integration_scheme = mc_state.config.base.integration_scheme

    def _predict_scaled_rates_with_epi(z_stencil_norm, cell_norm, epi_vec):
        # Use raw split PRNG keys end-to-end (uint32[2]).
        key = jnp.asarray(epi_vec, dtype=jnp.uint32)
        if key.shape[-1] != 2:
            raise ValueError(
                "MC dropout rollout expects epistemic key vectors of shape (2,), "
                f"got {key.shape}."
            )

        pred_nodes, pred_cells = model.apply(
            {"params": params},
            z_stencil_norm[None, ...],
            cell_norm[None, ...],
            deterministic=False,
            rngs={"dropout": key},
        )
        return pred_nodes[0, :, 1], pred_cells[0]

    rollout_single = make_rollout_with_epistemic_predictor(
        stats=stats,
        integration_scheme=integration_scheme,
        predict_scaled_rates_with_epi=_predict_scaled_rates_with_epi,
    )
    rollout_over_samples = jax.vmap(rollout_single, in_axes=(None, 0), out_axes=0)
    return jax.jit(rollout_over_samples)
