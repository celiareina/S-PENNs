"""Read and write versioned plate checkpoints."""

from dataclasses import asdict
import json
from pathlib import Path

from ..config import (
    SCHEMA,
    STATE_CONVENTION,
    assert_float32,
    enforce_gpu0_only_environment,
)

enforce_gpu0_only_environment()

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from ..models.epinet import EPINET_ARCHITECTURE_VERSION, EpinetModel
from ..models.potentials import BACKBONE_ARCHITECTURE_VERSION
from spenns.uq.artifacts import checksum, write_json


@jax.jit
def _tree_all_finite(tree) -> jax.Array:
    """Check losses and every parameter/optimizer leaf on the device."""
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(value)) for value in jax.tree_util.tree_leaves(tree)]))


def save_checkpoint(directory: Path, params, optimizer_state, epoch: int, model, *, status: str, metadata: dict):
    packet = dict(schema=SCHEMA, backbone_architecture_version=BACKBONE_ARCHITECTURE_VERSION,
                  params=params, optimizer=serialization.to_state_dict(optimizer_state), epoch=np.int32(epoch))
    if isinstance(model, EpinetModel):
        packet["prior"] = model.prior_params
        packet["epinet_architecture_version"] = EPINET_ARCHITECTURE_VERSION
    assert_float32(packet)
    path = directory/"model.msgpack"
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(serialization.to_bytes(packet))
    temporary.replace(path)
    record = dict(metadata, backbone_architecture_version=BACKBONE_ARCHITECTURE_VERSION,
                  status=status, epoch=epoch, checkpoint_sha256=checksum(path),
                  training=asdict(model.config), dropout_rate=model.network.dropout_rate)
    if isinstance(model, EpinetModel):
        record["epinet_architecture_version"] = EPINET_ARCHITECTURE_VERSION
    write_json(directory/"manifest.json", record)


def load_checkpoint(directory: Path, *, require_complete: bool = True):
    directory = Path(directory)
    record = json.loads((directory/"manifest.json").read_text())
    for field in ("source", "base_model"):
        if field in record:
            record[field] = str((directory / record[field]).resolve())
    if (record.get("schema") != SCHEMA or record.get("state_convention") != STATE_CONVENTION
            or (require_complete and record.get("status") != "complete")):
        raise ValueError("Incompatible or incomplete checkpoint")
    path = directory/"model.msgpack"
    if checksum(path) != record["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    packet = serialization.msgpack_restore(path.read_bytes())
    if packet.get("schema") != SCHEMA or int(packet["epoch"]) != record["epoch"]:
        raise ValueError("Checkpoint metadata mismatch")
    if (record.get("backbone_architecture_version") != BACKBONE_ARCHITECTURE_VERSION
            or packet.get("backbone_architecture_version") != BACKBONE_ARCHITECTURE_VERSION):
        raise ValueError(
            f"Checkpoint requires backbone architecture version {BACKBONE_ARCHITECTURE_VERSION}: "
            "softplus energy/entropy outputs and the gated 1D PICNN; retrain the backbone and dependent Epinets"
        )
    if record.get("kind") == "epinet" or "prior" in packet:
        if (record.get("epinet_architecture_version") != EPINET_ARCHITECTURE_VERSION
                or packet.get("epinet_architecture_version") != EPINET_ARCHITECTURE_VERSION):
            raise ValueError(
                f"Epinet checkpoint requires architecture version {EPINET_ARCHITECTURE_VERSION}: "
                "two-layer 1D Epinet heads with backbone hidden features and independent scalar priors; "
                "retrain the Epinet"
            )
    assert_float32(packet)
    if not bool(_tree_all_finite([value for name, value in packet.items() if name != "schema"])):
        raise FloatingPointError("Nonfinite checkpoint")
    return packet, record
