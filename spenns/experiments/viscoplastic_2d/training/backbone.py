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
from ..data.trajectory import load_mesh
from ..models.GENERIC import Model
from spenns.uq.artifacts import checksum
from .fit import train_model


def train_base(arrays, metadata, prepared: Path, directory: Path, config: TrainingConfig, *, dropout=False, member=None):
    reference = reference_config(metadata["reference_config"])
    mesh = load_mesh(Path(metadata["source"]), {"mesh": metadata["mesh"], "config": metadata["reference_config"]})
    model = Model(mesh, reference, metadata["scales"], config, config.dropout_rate if dropout else 0)
    key = jax.random.PRNGKey(config.seed)
    stream = 1000+member if member is not None else (2 if dropout else 1)
    key = jax.random.fold_in(key, stream)
    record = dict(schema=SCHEMA, prepared=str(prepared.resolve()), prepared_sha256=checksum(prepared/"manifest.json"),
                  reference_config=metadata["reference_config"], scales=metadata["scales"], seed_stream=stream,
                  mesh=metadata["mesh"], source=metadata["source"], source_sha256=metadata["source_sha256"],
                  method="mc_dropout" if dropout else ("deep_ensemble" if member is not None else "base"))
    return train_model(model, arrays, directory, record, key=key)
