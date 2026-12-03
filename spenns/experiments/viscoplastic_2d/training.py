"""Float32 GPU derivative fitting with full-data SOAP updates and held-out checks."""

from dataclasses import asdict
import json
from pathlib import Path
import time

from .config import (
    SCHEMA,
    STATE_CONVENTION,
    TrainingConfig,
    assert_float32,
    enforce_gpu0_only_environment,
    reference_config,
    verify_runtime,
)

enforce_gpu0_only_environment()

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from spenns.experiments import experiment_sources
from spenns.SOAP import soap
from .trajectory_data import load_mesh
from .models.GENERIC import Model
from .models.epinet import EPINET_ARCHITECTURE_VERSION, EpinetModel, sample_frame_indices
from .models.potentials import BACKBONE_ARCHITECTURE_VERSION
from spenns.uq.artifacts import checksum, write_json


@jax.jit
def _tree_all_finite(tree) -> jax.Array:
    """Check losses and every parameter/optimizer leaf on the device."""
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(value)) for value in jax.tree_util.tree_leaves(tree)]))


def training_batches(arrays: dict, batch_size: int | None) -> dict:
    count = len(arrays["features"])
    if count < 1 or (batch_size is not None and batch_size < 1):
        raise ValueError("Training needs positive batch size and nonempty frames")
    batch_size = count if batch_size is None else min(batch_size, count)
    padded = (-count) % batch_size
    result = {}
    for name, value in arrays.items():
        value = np.pad(value, ((0, padded),)+((0, 0),)*(value.ndim-1), mode="edge")
        result[name] = jnp.asarray(value.reshape((-1, batch_size)+value.shape[1:]))
    result["mask"] = jnp.asarray(np.r_[np.ones(count, np.float32), np.zeros(padded, np.float32)].reshape(-1, batch_size))
    return result


def rate_errors(model, params, batch, key, *, stochastic: bool):
    if isinstance(model, EpinetModel):
        indices = sample_frame_indices(key, batch["trajectory_ids"], model.config)
        stress, internal = jax.vmap(lambda x, z: model.local(params, x, z))(batch["features"], indices)
    elif stochastic and model.network.dropout_rate > 0:
        keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(batch["trajectory_ids"])
        stress, internal = jax.vmap(lambda x, k: model.local(params, x, key=k))(batch["features"], keys)
    else:
        stress, internal = jax.vmap(lambda x: model.local(params, x))(batch["features"])
    momentum = -jax.vmap(model.internal_force)(stress)*model.rho/model.mass
    momentum_error = ((momentum-batch["momentum_rate"])/model.target_std[0])**2
    nodal_weight = jnp.where(model.boundary, 0, model.mass)
    momentum_mse = jnp.sum(momentum_error*nodal_weight, axis=-1)/jnp.sum(nodal_weight)
    internal_error = ((internal-batch["internal_rate"])/model.target_std[1:])**2
    internal_mse = jnp.sum(internal_error*model.weights[None, :, None], axis=1)/jnp.sum(model.weights)
    components = jnp.concatenate((momentum_mse[:, None], internal_mse), axis=-1)
    return jnp.sum(components*batch["mask"][:, None], axis=0)


def component_loss(components):
    return (components[0]+jnp.mean(components[1:3])+components[3])/3


def build_step_functions(model, optimizer, train_count, validation_count, key):
    """Build the full-data update and validation used by training and batch checks."""
    def loss(p, batch, epoch_key):
        errors = rate_errors(model, p, batch, epoch_key, stochastic=True)
        return component_loss(errors)/train_count, errors/train_count

    @jax.jit
    def update(p, state, epoch_key, batches):
        initial = (jax.tree.map(jnp.zeros_like, p), jnp.zeros(4, jnp.float32))

        def accumulate(carry, batch):
            gradient, errors = carry
            (_, batch_errors), batch_gradient = jax.value_and_grad(loss, has_aux=True)(p, batch, epoch_key)
            return (jax.tree.map(jnp.add, gradient, batch_gradient), errors+batch_errors), None

        (gradient, errors), _ = jax.lax.scan(accumulate, initial, batches)
        updates, state = optimizer.update(gradient, state, p)
        p = optax.apply_updates(p, updates)
        finite = _tree_all_finite((p, state, gradient, errors))
        return p, state, errors, finite

    @jax.jit
    def validate(p, batches):
        def step(errors, batch):
            return errors+rate_errors(model, p, batch, jax.random.fold_in(key, 2), stochastic=False), None
        errors, _ = jax.lax.scan(step, jnp.zeros(4, jnp.float32), batches)
        return errors/validation_count

    return update, validate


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


def train_model(model, arrays: dict, directory: Path, metadata: dict, *, key, params=None, resume=False):
    directory = Path(directory)
    cfg: TrainingConfig = model.config
    runtime_record = verify_runtime()
    is_epinet = isinstance(model, EpinetModel)
    epochs = cfg.epinet_epochs if is_epinet else cfg.base_epochs
    if epochs < 1 or cfg.validation_interval < 1:
        raise ValueError("Epoch counts and validation interval must be positive")
    if directory.exists() and any(directory.iterdir()) and not resume:
        raise FileExistsError(f"Training output already exists: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    params = model.initialize(jax.random.fold_in(key, 0)) if params is None else params
    learning_rate = cfg.epinet_learning_rate if is_epinet else cfg.learning_rate
    weight_decay = cfg.epinet_weight_decay if is_epinet else cfg.weight_decay
    optimizer = soap(learning_rate=learning_rate, weight_decay=weight_decay)
    optimizer_state = optimizer.init(params)
    start_epoch = 0
    if resume:
        packet, saved = load_checkpoint(directory, require_complete=False)
        if (saved["training"] != asdict(cfg) or saved["dropout_rate"] != model.network.dropout_rate
                or saved["kind"] != ("epinet" if is_epinet else "base")
                or any(saved.get(name) != value for name, value in metadata.items())):
            raise ValueError("Resume configuration or checkpoint dependency mismatch")
        params = jax.tree.map(jnp.asarray, packet["params"])
        optimizer_state = serialization.from_state_dict(optimizer_state, packet["optimizer"])
        start_epoch = int(packet["epoch"])
        if is_epinet:
            model.prior_params = jax.tree.map(jnp.asarray, packet["prior"])
        if not 0 <= start_epoch <= epochs:
            raise ValueError("Resume epoch is outside the configured training horizon")
        if start_epoch == epochs:
            if saved["status"] != "complete":
                raise ValueError("Resume checkpoint at the final epoch is not complete")
            return params
    train = training_batches(arrays["train"], cfg.batch_size)
    validation = training_batches(arrays["validation"], cfg.batch_size)
    train_count = jnp.sum(train["mask"])
    validation_count = jnp.sum(validation["mask"])

    update, validate = build_step_functions(model, optimizer, train_count, validation_count, key)

    package = Path(__file__).resolve().parent
    source_hashes = {name: checksum(path) for name, path in experiment_sources(package).items()}
    record = dict(metadata, schema=SCHEMA, state_convention=STATE_CONVENTION,
                  backbone_architecture_version=BACKBONE_ARCHITECTURE_VERSION,
                  kind="epinet" if is_epinet else "base", runtime=runtime_record,
                  source_code_sha256=source_hashes)
    if is_epinet:
        record["epinet_architecture_version"] = EPINET_ARCHITECTURE_VERSION
    history_path = directory/"history.jsonl"
    start = time.monotonic()
    write_json(directory/"manifest.json", dict(record, status="running", epoch=start_epoch))
    try:
        for epoch in range(start_epoch+1, epochs+1):
            params, optimizer_state, errors, finite = update(params, optimizer_state, jax.random.fold_in(key, epoch+100), train)
            if not bool(finite):
                raise FloatingPointError(f"Nonfinite training update at epoch {epoch}")
            if epoch == start_epoch+1 or epoch % cfg.validation_interval == 0 or epoch == epochs:
                val = np.asarray(validate(params, validation))
                if not np.isfinite(val).all():
                    raise FloatingPointError(f"Nonfinite validation loss at epoch {epoch}")
                item = dict(epoch=epoch, elapsed_seconds=time.monotonic()-start,
                            train_components=np.asarray(errors).tolist(), validation_components=val.tolist(),
                            train_loss=float(component_loss(errors)), validation_loss=float(component_loss(val)))
                with history_path.open("a") as stream:
                    stream.write(json.dumps(item, allow_nan=False)+"\n")
                print(json.dumps(item), flush=True)
                save_checkpoint(directory, params, optimizer_state, epoch, model,
                                status="complete" if epoch == epochs else "running", metadata=record)
    except Exception as error:
        latest = json.loads((directory/"manifest.json").read_text())
        latest.update(status="failed", error=str(error))
        write_json(directory/"manifest.json", latest)
        raise
    return params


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


def train_ensemble(arrays, metadata, prepared, directory, config):
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = dict(schema=SCHEMA, state_convention=STATE_CONVENTION, status="running", kind="ensemble", method="deep_ensemble", members=[],
                  training=asdict(config), reference_config=metadata["reference_config"], scales=metadata["scales"],
                  mesh=metadata["mesh"], source=metadata["source"], source_sha256=metadata["source_sha256"])
    write_json(directory/"manifest.json", record)
    try:
        for member in range(config.ensemble_members):
            path = directory/f"member_{member:02d}"
            train_base(arrays, metadata, prepared, path, config, member=member)
            record["members"].append(dict(directory=path.name, sha256=checksum(path/"model.msgpack")))
            write_json(directory/"manifest.json", record)
        record["status"] = "complete"
        write_json(directory/"manifest.json", record)
    except Exception as error:
        record.update(status="failed", error=str(error))
        write_json(directory/"manifest.json", record)
        raise
