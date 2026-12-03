"""Float32 GPU derivative fitting with full-data SOAP updates and held-out checks."""

from pathlib import Path

from ..config import (
    SCHEMA,
    TrainingConfig,
    enforce_gpu0_only_environment,
    reference_config,
)

enforce_gpu0_only_environment()

import jax
import jax.numpy as jnp
from ..data.trajectory import load_mesh
from ..models.epinet import EpinetModel
from spenns.uq.artifacts import checksum
from .checkpoint import load_checkpoint
from .fit import train_model


def train_epinet(arrays, metadata, prepared: Path, directory: Path, base_directory: Path, config: TrainingConfig):
    base, base_record = load_checkpoint(base_directory)
    if (base_record["dropout_rate"] != 0 or base_record["prepared_sha256"] != checksum(prepared/"manifest.json")
            or base_record["training"]["width"] != config.width or base_record["training"]["layers"] != config.layers):
        raise ValueError("Frozen backbone architecture/prepared data mismatch")
    reference = reference_config(metadata["reference_config"])
    mesh = load_mesh(Path(metadata["source"]), {"mesh": metadata["mesh"], "config": metadata["reference_config"]})
    model = EpinetModel(mesh, reference, metadata["scales"], config, jax.tree.map(jnp.asarray, base["params"]))
    record = dict(schema=SCHEMA, prepared=str(prepared.resolve()), prepared_sha256=checksum(prepared/"manifest.json"),
                  reference_config=metadata["reference_config"], scales=metadata["scales"],
                  base_model=str(base_directory.resolve()), base_sha256=checksum(base_directory/"model.msgpack"),
                  mesh=metadata["mesh"], source=metadata["source"], source_sha256=metadata["source_sha256"], method="epinet")
    # Separate deterministic streams from the same master seed, not seed sweeps.
    stream = {"uniform": 3, "exponential": 4, "half_normal": 5}[config.index_distribution]
    return train_model(model, arrays, directory, record, key=jax.random.fold_in(jax.random.PRNGKey(config.seed), stream))
