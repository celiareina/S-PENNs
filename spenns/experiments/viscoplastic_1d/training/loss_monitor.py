"""Stop at the first invalid optimizer update and record training progress."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from spenns.uq.artifacts import assert_float32


def checked_loss(loss, *updates):
    """Propagate invalid gradients, weights or optimizer state to the host check."""
    finite = jnp.isfinite(loss)
    for value in jax.tree_util.tree_leaves(updates):
        finite = finite & jnp.all(jnp.isfinite(value))
    return jnp.where(finite, loss, jnp.asarray(jnp.nan, dtype=loss.dtype))


def write_progress(directory: Path | None, **values) -> None:
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "training_progress.json"
    temporary = path.with_suffix(".tmp")
    values["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def require_finite_loss(loss, *, phase: str, epoch: int, directory: Path | None) -> float:
    value = float(loss)
    if not np.isfinite(value):
        message = f"Nonfinite {phase} result at epoch {epoch}; stopping without retry."
        write_progress(directory, status="failed_nonfinite", phase=phase, epoch=epoch,
                       value=str(value), error=message)
        raise FloatingPointError(message)
    return value


def require_finite_parameters(parameters) -> None:
    assert_float32(parameters)
    if not all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree_util.tree_leaves(parameters)):
        raise RuntimeError("Training produced non-finite parameters.")
