"""Saved, auditable deterministic and chunked stochastic trajectories."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

from ..config import (
    ACCURACY_FIELDS,
    DEFAULT_DATA_ROOT,
    DEFAULT_SAMPLE_BATCH_SIZE,
    FIELDS,
    INTERVAL_ALPHA,
    SCHEMA,
    STATE_CONVENTION,
    TrainingConfig,
    assert_float32,
    enforce_gpu0_only_environment,
    integer_ratio,
    reference_config,
    verify_runtime,
)

enforce_gpu0_only_environment()

import jax
import jax.numpy as jnp
import numpy as np
from ..data.trajectory import load_case, load_collection, load_mesh
from ..data.fem import Mesh, make_mesh
from ..models.GENERIC import Model
from ..models.epinet import EpinetModel, sample_indices
from ..data.perzyna_dynamics import State
from spenns.uq.artifacts import checksum, write_json
from spenns.uq.cp_std import conformal_rank
from .rollout import accuracy_metrics, check_rollout, field_masks, flatten_state, make_rollout, state_from_arrays
from ..training.checkpoint import load_checkpoint

RAW_COVERAGE_LEVELS = (.5, .6, .7, .8, .95)
SCORE_ESTIMATOR = "empirical_CRPS_and_all_pairs_full_rollout_energy_score"
TEMPERATURE_REPRESENTATION = dict(integration="increment", statistics="increment", saved_state="absolute")
STATISTIC_FIELDS = ("mean", "reference", "lower", "upper", "lower_calibrated", "upper_calibrated")


def absolute_statistics(centered: dict, thermal, temperature: float) -> dict:
    """Store absolute fields plus unrounded thermal statistics for later scoring."""
    result = dict(centered, temperature_origin=np.float32(temperature))
    for name in STATISTIC_FIELDS:
        if name in centered:
            result[name] = centered[name].copy()
            result[f"temperature_increment_{name}"] = centered[name][:, thermal].copy()
            result[name][:, thermal] += np.float32(temperature)
    return result


def centered_statistics(saved, thermal) -> dict:
    """Recover scoring arrays without subtracting already rounded Kelvin outputs."""
    result = {}
    for name in STATISTIC_FIELDS:
        if name in saved:
            result[name] = saved[name].copy()
            result[name][:, thermal] = saved[f"temperature_increment_{name}"]
    return result


def temperature_increment_statistics(record: dict) -> bool:
    """Keep the explicitly retained baseline archives in their original coordinates."""
    representation = record.get("temperature_representation")
    if representation == TEMPERATURE_REPRESENTATION:
        return True
    if representation is None and record.get("method") in ("deep_ensemble", "mc_dropout"):
        return False
    raise ValueError("Replay predictions with temperature-increment integration and statistics")


def scoring_statistics(saved, thermal, record: dict) -> dict:
    if temperature_increment_statistics(record):
        return centered_statistics(saved, thermal)
    return {name: saved[name] for name in STATISTIC_FIELDS if name in saved}


def energy_score_distance_sums(samples: np.ndarray, reference: np.ndarray):
    """Squared unscaled distances for a chunk of forecast entries, in float32."""
    assert_float32((samples, reference))
    errors = (samples-reference).reshape(len(samples), -1)
    observed = np.sum(errors*errors, axis=1, dtype=np.float32)
    # Center on the ensemble to retain small pair distances despite a shared bias.
    centered = errors-np.mean(errors, axis=0, dtype=np.float32)
    norms = np.sum(centered*centered, axis=1, dtype=np.float32)
    paired = norms[:, None]+norms[None, :]-np.float32(2)*(centered@centered.T)
    np.maximum(paired, np.float32(0), out=paired)
    np.fill_diagonal(paired, np.float32(0))
    return observed, paired


def energy_score_from_sums(observed: np.ndarray, paired: np.ndarray) -> np.float32:
    """Empirical full-rollout ES, including all ordered pairs and the diagonal."""
    assert_float32((observed, paired))
    return (np.mean(np.sqrt(observed), dtype=np.float32)
            -np.float32(.5)*np.mean(np.sqrt(paired), dtype=np.float32))


def verify_scoring(record: dict) -> None:
    if record.get("score_estimator") != SCORE_ESTIMATOR:
        raise ValueError("Replay the frozen model to compute the unscaled all-pairs full-rollout energy score")


def load_model(directory: Path, source: Path | None = None):
    manifest = json.loads((Path(directory)/"manifest.json").read_text())
    if manifest.get("kind") == "ensemble":
        if (manifest.get("schema") != SCHEMA or manifest.get("state_convention") != STATE_CONVENTION
                or manifest.get("status") != "complete"):
            raise ValueError("Incomplete ensemble")
        manifest["source"] = str((Path(directory) / manifest["source"]).resolve())
        members = []
        for member in manifest["members"]:
            path = Path(directory)/member["directory"]
            if checksum(path/"model.msgpack") != member["sha256"]:
                raise ValueError("Ensemble member hash mismatch")
            model, params, mesh, record = load_model(path, source)
            if record["scales"] != manifest["scales"] or record["training"] != manifest["training"]:
                raise ValueError("Ensemble member configuration mismatch")
            members.append(params)
        if len(members) != manifest["training"]["ensemble_members"] or len(members) < 2:
            raise ValueError("Incomplete ensemble member count")
        model.ensemble_size = len(members)
        manifest["checkpoint_sha256"] = checksum(Path(directory)/"manifest.json")
        return model, jax.tree.map(lambda *values: jnp.stack(values), *members), mesh, manifest
    packet, record = load_checkpoint(directory)
    # Interval settings are evaluation policy, not a dependency of frozen weights.
    cfg = TrainingConfig(**dict(record["training"], cp_alpha=INTERVAL_ALPHA))
    trained_reference = reference_config(record["reference_config"])
    target = Path(source) if source is not None else Path(record["source"])
    collection = load_collection(target)
    reference = reference_config(collection["config"])
    verify_reference_identity(record, collection)
    expected = asdict(trained_reference)
    actual = asdict(reference)
    for key in ("angular_cells", "radial_cells", "dt", "output_dt"):
        expected.pop(key)
        actual.pop(key)
    if expected != actual:
        raise ValueError("Transfer must preserve material, geometry, seed and loading protocol")
    mesh = load_mesh(target, collection)
    params = jax.tree.map(jnp.asarray, packet["params"])
    if record["kind"] == "epinet":
        base_path = Path(record["base_model"])
        base, _ = load_checkpoint(base_path)
        if checksum(base_path/"model.msgpack") != record["base_sha256"]:
            raise ValueError("Frozen backbone changed")
        model = EpinetModel(mesh, reference, record["scales"], cfg, jax.tree.map(jnp.asarray, base["params"]),
                            jax.tree.map(jnp.asarray, packet["prior"]))
    else:
        model = Model(mesh, reference, record["scales"], cfg, record["dropout_rate"])
    return model, params, mesh, record


def save_geometry(directory: Path, mesh) -> dict:
    path = directory/"mesh.npz"
    np.savez_compressed(path, nodes=mesh.nodes, connectivity=mesh.connectivity, shape=mesh.shape,
                        gradient=mesh.gradient, weights=mesh.weights, mass=mesh.mass, boundary=mesh.boundary,
                        boundary_profiles=mesh.boundary_profiles,
                        quad_coordinates=np.einsum("qi,qij->qj", mesh.shape, mesh.nodes[mesh.connectivity]))
    return dict(file=path.name, sha256=checksum(path))


def verify_reference_identity(saved: dict, target: dict) -> None:
    source = Path(saved["source"])/"manifest.json"
    if checksum(source) != saved["source_sha256"]:
        raise ValueError("Training reference manifest changed")
    original = json.loads(source.read_text())
    if target["amplitudes"] != original["amplitudes"] or target["splits"] != original["splits"]:
        raise ValueError("Evaluation must preserve the training collection's loading identities and held-out splits")


def evaluate_base(model_directory: Path, source: Path, output: Path, *, index: int | None = None,
                  dt: float | None = None, maximum_rl2e: float = .1) -> dict:
    runtime_record = verify_runtime()
    manifest = load_collection(source)
    reference = reference_config(manifest["config"])
    model, params, mesh, saved = load_model(model_directory, source)
    verify_reference_identity(saved, manifest)
    if saved["kind"] != "base" or saved["dropout_rate"] != 0:
        raise ValueError("Base qualification requires a deterministic base checkpoint")
    if "validation" not in manifest["included_splits"]:
        raise ValueError("Base qualification requires the validation reference partition")
    index = manifest["splits"]["validation"][0] if index is None else index
    if index not in manifest["splits"]["validation"]:
        raise ValueError("Base qualification must use the validation partition")
    if not np.isfinite(maximum_rl2e) or maximum_rl2e <= 0:
        raise ValueError("The accuracy threshold must be finite and positive")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    arrays = load_case(source, manifest, index)
    step = model.config.rollout_dt if dt is None else dt
    temperature = reference.material.reference_temperature
    predict = make_rollout(model, step, reference.output_dt, len(arrays["time"])-1, temperature_increment=True)
    started = time.monotonic()
    states, thermodynamics, work = predict(params, state_from_arrays(arrays, 0, temperature_origin=temperature),
                                          jnp.asarray(manifest["amplitudes"][index], jnp.float32))
    states, thermodynamics, work = jax.device_get((states, thermodynamics, work))
    truth = flatten_state(state_from_arrays(arrays, temperature_origin=temperature))
    prediction = flatten_state(states)
    _, groups = field_masks(mesh)
    path = output/"trajectory.npz"
    np.savez_compressed(path, **absolute_statistics(dict(reference=truth, mean=prediction), groups[-1], temperature),
                        time=arrays["time"],
                        thermodynamics=thermodynamics, boundary_work=work)
    record = dict(schema=SCHEMA, state_convention=STATE_CONVENTION, status="failed",
                  trajectory_index=index, qualification_split="validation", model=str(Path(model_directory).resolve()),
                  checkpoint_sha256=saved["checkpoint_sha256"], source=str(Path(source).resolve()),
                  source_sha256=checksum(Path(source)/"manifest.json"), runtime=runtime_record,
                  reference_config=asdict(reference), accuracy_fields=list(ACCURACY_FIELDS),
                  temperature_representation=TEMPERATURE_REPRESENTATION,
                  accuracy_source_sha256=checksum(Path(__file__).with_name("rollout.py")),
                  geometry=save_geometry(output, mesh), dt=step, elapsed_seconds=time.monotonic()-started,
                  maximum_accepted_field_rl2e=maximum_rl2e, archive_sha256=checksum(path))
    try:
        check_rollout(states)
        assert_float32((thermodynamics, work))
        if not np.isfinite(thermodynamics).all() or not np.isfinite(work).all():
            raise FloatingPointError("Nonfinite thermodynamic diagnostic in base qualification")
        metrics = accuracy_metrics(prediction, truth, groups, temperature, temperature_increment=True)
        metrics["field_rl2e"] = dict(zip(ACCURACY_FIELDS, metrics["field_rl2e"], strict=True))
        balance = thermodynamics[:, 0]-thermodynamics[0, 0]-work
        scale = max(float(np.max(np.abs(work))), 1e-12)
        energy_error = float(np.max(np.abs(balance))/scale)
        entropy_drop = float(np.min(np.diff(thermodynamics[:, 1])))
        if not np.isfinite([energy_error, entropy_drop]).all():
            raise FloatingPointError("Nonfinite thermodynamic balance in base qualification")
        minimum_temperature_rise = np.min(states.theta)
        record.update(**metrics, energy_work_relative_error=energy_error,
                      minimum_entropy_increment=entropy_drop,
                      minimum_temperature=float(minimum_temperature_rise+np.float32(temperature)),
                      minimum_temperature_rise=float(minimum_temperature_rise))
        if max(record["field_rl2e"].values()) > maximum_rl2e:
            raise ValueError(f"Base rollout failed accuracy gate: field RL2E={record['field_rl2e']}")
        if energy_error > .01:
            raise ValueError(f"Base rollout has excessive energy/work integration error: {energy_error}")
        record["status"] = "passed"
    except (ValueError, FloatingPointError) as error:
        record["error"] = str(error)
        write_json(output/"manifest.json", record)
        raise
    write_json(output/"manifest.json", record)
    return record


def load_base_gate(directory: Path, model_directory: Path, source: Path, dt: float) -> dict:
    """Reuse only an unchanged validation rollout with the current acceptance settings."""
    record = json.loads((directory/"manifest.json").read_text())
    manifest = json.loads((source/"manifest.json").read_text())
    expected = dict(schema=SCHEMA, state_convention=STATE_CONVENTION, status="passed",
                    temperature_representation=TEMPERATURE_REPRESENTATION,
                    qualification_split="validation", accuracy_fields=list(ACCURACY_FIELDS),
                    checkpoint_sha256=checksum(model_directory/"model.msgpack"),
                    source=str(source.resolve()), source_sha256=checksum(source/"manifest.json"),
                    accuracy_source_sha256=checksum(Path(__file__).with_name("rollout.py")),
                    dt=dt, maximum_accepted_field_rl2e=.1)
    if (any(record.get(name) != value for name, value in expected.items())
            or record["trajectory_index"] not in manifest["splits"]["validation"]
            or record["archive_sha256"] != checksum(directory/"trajectory.npz")
            or record["geometry"]["sha256"] != checksum(directory/record["geometry"]["file"])):
        raise ValueError("Base validation gate failed or is stale; diagnose before continuing")
    errors = [record["field_rl2e"][name] for name in ACCURACY_FIELDS]
    errors = np.asarray(errors+[record["energy_work_relative_error"]], np.float32)
    if not np.isfinite(errors).all() or np.any(errors[:-1] > .1) or errors[-1] > .01:
        raise ValueError("Base validation gate does not meet the acceptance thresholds")
    return record


def empirical_statistics(samples: np.ndarray, truth: np.ndarray, alpha: float, *,
                         groups=None, exclude_initial=False) -> dict:
    """Float32 empirical CRPS, quantiles and population standard deviation."""
    samples = np.asarray(samples, np.float32)
    if not 0 < alpha < 1:
        raise ValueError("Interval alpha must lie in (0, 1)")
    if samples.ndim != 3 or samples.shape[1:] != truth.shape or len(samples) < 2:
        raise ValueError("Need at least two samples with matching full reference frames")
    if not np.isfinite(samples).all():
        raise FloatingPointError("Nonfinite predictive samples")
    count = len(samples)
    # Center each forecast entry before reducing across realizations; in
    # particular, theta's 298 K offset must not inflate float32 variance.
    origin = samples[0]
    centered = samples-origin
    ordered = np.sort(samples, axis=0)
    coefficient = (2*np.arange(1, count+1, dtype=np.float32)-np.float32(count+1))/np.float32(count*count)
    crps = np.mean(np.abs(centered-(truth-origin)), axis=0, dtype=np.float32)-np.sum((ordered-origin)*coefficient[:, None, None], axis=0)

    def quantile(level):
        location = np.float32(level)*np.float32(count-1)
        lower, upper = int(np.floor(location)), int(np.ceil(location))
        fraction = np.float32(location-lower)
        # Interpolate original order statistics; centering can erase small
        # values and move tied quantiles, breaking nested interval coverage.
        difference = ordered[upper]-ordered[lower]
        if fraction < np.float32(.5):
            return ordered[lower]+fraction*difference
        return ordered[upper]-(np.float32(1)-fraction)*difference

    result = dict(mean=origin+np.mean(centered, axis=0, dtype=np.float32), std=np.std(centered, axis=0, dtype=np.float32),
                  lower=quantile(alpha/2), upper=quantile(1-alpha/2), crps=crps.astype(np.float32))
    if groups is not None:
        selection = slice(1 if exclude_initial else 0, None)
        covered_counts, width_sums = [], []
        for level in RAW_COVERAGE_LEVELS:
            lower, upper = quantile((1-level)/2), quantile((1+level)/2)
            covered = ((truth >= lower) & (truth <= upper))[selection]
            width = (upper-lower)[selection]
            covered_counts.append([np.sum(covered[:, group], dtype=np.float32) for group in groups])
            width_sums.append([np.sum(width[:, group], dtype=np.float32) for group in groups])
        result.update(raw_covered_counts=np.asarray(covered_counts, np.float32),
                      raw_width_sums=np.asarray(width_sums, np.float32),
                      raw_entry_counts=np.asarray([truth[selection, group].size for group in groups], np.float32))
    return result


def calibration_scores(reference, mean, std, std_floor, active):
    """Score only forecast coordinates; given initial/boundary values stay zero."""
    if (reference.ndim != 2 or len(reference) < 2 or mean.shape != reference.shape
            or std.shape != reference.shape or std_floor.shape != reference.shape[1:]
            or active.shape != reference.shape[1:] or active.dtype != np.bool_
            or any(value.dtype != np.float32 for value in (reference, mean, std, std_floor))):
        raise ValueError("Calibration requires matching float32 grids and a boolean active mask")
    selection = np.s_[1:, active]
    if (not np.isfinite(std[selection]).all() or np.any(std[selection] < 0)
            or not np.isfinite(std_floor[active]).all() or np.any(std_floor[active] <= 0)):
        raise ValueError("Calibration needs nonnegative spread and a positive finite floor")
    scores = np.zeros_like(reference)
    scores[selection] = np.abs(reference[selection]-mean[selection])/np.maximum(std[selection], std_floor[active])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite calibration scores at forecast coordinates")
    return scores


def conformal_quantile(scores: np.ndarray, alpha: float) -> np.ndarray:
    if not 0 < alpha < 1 or scores.dtype != np.float32 or not np.isfinite(scores).all():
        raise ValueError("CP-STD needs finite float32 scores and alpha in (0, 1)")
    rank = conformal_rank(len(scores), alpha)
    if rank > len(scores):
        raise ValueError("Too few calibration trajectories for the requested finite conformal quantile")
    return np.partition(scores, rank-1, axis=0)[rank-1]


def state_scales(model, mesh):
    return np.concatenate((np.full(mesh.n_nodes, 2*model.reference.length*float(jnp.mean(model.std[:2])), np.float32),
                           mesh.mass/np.float32(model.reference.material.rho)*np.float32(model.std[2]),
                           np.repeat(np.asarray(model.std[3:]), mesh.n_quad))).astype(np.float32)


def batched_predictor(model, dt, interval, length, ensemble):
    predictor = make_rollout(model, dt, interval, length, temperature_increment=True)
    if isinstance(model, EpinetModel):
        def realization(p, state, amplitude, index, random_key, start):
            return predictor(p, state, amplitude, index=index, start_time=start)
    else:
        def realization(p, state, amplitude, index, random_key, start):
            return predictor(p, state, amplitude, key=random_key, start_time=start)
    return jax.jit(jax.vmap(realization, in_axes=(0 if ensemble else None, 0, None, 0, 0, None)))


def predict_distribution(model, params, mesh, arrays, amplitudes, *, key, samples: int,
                         dt: float, batch_size: int, chunk_frames: int, failed_path: Path, evaluators=None,
                         dropout_keys=None):
    if samples < 2 or batch_size < 1 or chunk_frames < 1:
        raise ValueError("Require >=2 samples and positive evaluation batch/chunk sizes")
    cfg = model.config
    if len(arrays["time"]) < 2:
        raise ValueError("Prediction needs the initial state and at least one forecast time")
    ensemble = hasattr(model, "ensemble_size")
    if ensemble and samples != model.ensemble_size:
        raise ValueError("Each ensemble member must be evaluated exactly once")
    count = len(arrays["time"])
    interval = float(arrays["time"][1]-arrays["time"][0])
    temperature = model.reference.material.reference_temperature
    truth = flatten_state(state_from_arrays(arrays, temperature_origin=temperature))
    active, groups = field_masks(mesh)
    scales = state_scales(model, mesh)
    floor = np.maximum(scales*np.float32(1e-6), np.float32(1e-12))
    initial = state_from_arrays(arrays, 0, temperature_origin=temperature)
    states = State(*(jnp.broadcast_to(x, (samples,)+x.shape) for x in initial))
    indices = sample_indices(key, (samples,), cfg) if isinstance(model, EpinetModel) else None
    if dropout_keys is None:
        keys = jax.random.split(key, samples)
    else:
        if not model.network.dropout_rate or dropout_keys.shape != (samples, 2) or dropout_keys.dtype != np.uint32:
            raise ValueError("Expected one saved uint32 PRNG key per dropout realization")
        keys = jnp.asarray(dropout_keys)
    statistics = {name: [] for name in ("mean", "std", "lower", "upper", "crps")}
    raw_covered_counts = np.zeros((len(RAW_COVERAGE_LEVELS), len(groups)), np.float32)
    raw_width_sums = np.zeros_like(raw_covered_counts)
    raw_entry_counts = np.zeros(len(groups), np.float32)
    truth_distance = np.zeros(samples, np.float32)
    pair_distance = np.zeros((samples, samples), np.float32)
    cumulative_work = np.zeros(samples, np.float32)
    initial_energy = None
    maximum_balance = np.zeros(samples, np.float32)
    maximum_work = np.zeros(samples, np.float32)
    minimum_entropy_increment = np.float32(np.inf)
    mean_thermodynamics, mean_work = [], []
    evaluators = {} if evaluators is None else evaluators
    started = time.monotonic()
    for first in range(0, count-1, chunk_frames):
        length = min(chunk_frames, count-1-first)
        cache_key = (length, dt, interval, ensemble)
        if cache_key not in evaluators:
            evaluators[cache_key] = batched_predictor(model, dt, interval, length, ensemble)
        chunks = []
        diagnostic_chunks, work_chunks = [], []
        next_states = []
        for start in range(0, samples, batch_size):
            stop = min(start+batch_size, samples)
            batch_state = State(*(x[start:stop] for x in states))
            z = indices[start:stop] if indices is not None else jnp.zeros((stop-start, cfg.index_dim), jnp.float32)
            batch_params = jax.tree.map(lambda p: p[start:stop], params) if ensemble else params
            predicted, thermodynamics, work = evaluators[cache_key](batch_params, batch_state, amplitudes, z,
                                                                  keys[start:stop], jnp.float32(arrays["time"][first]))
            predicted = jax.device_get(predicted)
            try:
                check_rollout(predicted)
                if not np.isfinite(thermodynamics).all() or not np.isfinite(work).all():
                    raise FloatingPointError("Nonfinite thermodynamic diagnostic")
            except FloatingPointError:
                np.savez_compressed(failed_path, **dict(zip(State._fields, predicted, strict=True)),
                                    temperature_origin=np.float32(temperature), first_frame=first, sample_start=start,
                                    indices=np.asarray(z), keys=np.asarray(keys[start:stop]))
                raise
            chunks.append(flatten_state(predicted))
            diagnostic_chunks.append(np.asarray(thermodynamics))
            work_chunks.append(np.asarray(work))
            next_states.append(State(*(x[:, -1] for x in predicted)))
        states = State(*(jnp.asarray(np.concatenate([state[i] for state in next_states])) for i in range(4)))
        chunk = np.concatenate(chunks)
        selection = slice(0 if first == 0 else 1, None)
        selected_truth = truth[first:first+length+1][selection]
        selected = chunk[:, selection]
        thermo = np.concatenate(diagnostic_chunks)
        work = np.concatenate(work_chunks)+cumulative_work[:, None]
        if initial_energy is None:
            initial_energy = thermo[:, 0, 0]
        balance = thermo[:, :, 0]-initial_energy[:, None]-work
        maximum_balance = np.maximum(maximum_balance, np.max(np.abs(balance), axis=1))
        maximum_work = np.maximum(maximum_work, np.max(np.abs(work), axis=1))
        minimum_entropy_increment = np.minimum(minimum_entropy_increment, np.min(np.diff(thermo[:, :, 1], axis=1)))
        cumulative_work = work[:, -1]
        mean_thermodynamics.append(np.mean(thermo[:, selection], axis=0, dtype=np.float32))
        mean_work.append(np.mean(work[:, selection], axis=0, dtype=np.float32))
        summary = empirical_statistics(selected, selected_truth, cfg.cp_alpha,
                                       groups=groups, exclude_initial=first == 0)
        raw_covered_counts += summary["raw_covered_counts"]
        raw_width_sums += summary["raw_width_sums"]
        raw_entry_counts += summary["raw_entry_counts"]
        for name in statistics:
            statistics[name].append(summary[name])
        # The initial state and prescribed coordinates do not enter scores.
        forecast = chunk[:, 1:, active]
        observed, paired = energy_score_distance_sums(forecast, truth[first+1:first+length+1, active])
        truth_distance += observed
        pair_distance += paired
    result = {name: np.concatenate(values) for name, values in statistics.items()}
    score = energy_score_from_sums(truth_distance, pair_distance)
    result.update(reference=truth, time=arrays["time"], std_floor=floor,
                  raw_coverage_levels=np.asarray(RAW_COVERAGE_LEVELS, np.float32),
                  raw_coverage_by_level=raw_covered_counts/raw_entry_counts,
                  raw_mean_width_by_level=raw_width_sums/raw_entry_counts,
                  thermodynamics_mean=np.concatenate(mean_thermodynamics), boundary_work_mean=np.concatenate(mean_work),
                  maximum_energy_work_error=np.max(maximum_balance/np.maximum(maximum_work, np.float32(1e-12))),
                  minimum_entropy_increment=minimum_entropy_increment,
                  field_crps=np.asarray([np.mean(result["crps"][1:, group], dtype=np.float32) for group in groups], np.float32),
                  energy_score=np.float32(score), energy_observation_squared_distances=truth_distance,
                  energy_pair_squared_distances=pair_distance,
                  samples=np.int32(samples), elapsed_seconds=np.float32(time.monotonic()-started))
    result.pop("crps")
    return absolute_statistics(result, groups[-1], temperature)


def load_resumable_results(directory: Path, expected: dict) -> dict:
    """Validate saved trajectories before resuming either held-out partition."""
    saved = json.loads((directory/"manifest.json").read_text())
    if (saved.get("status") != "running" or saved.get("error")
            or any(directory.glob("failed*.npz"))):
        raise ValueError("Resume requires an interrupted evaluation without a rollout failure")
    for name, value in expected.items():
        if name not in ("status", "runtime", "cases", "geometry") and saved.get(name) != value:
            raise ValueError(f"Evaluation resume identity mismatch: {name}")
    if any(case["split"] not in ("calibration", "test") for case in saved["cases"]):
        raise ValueError("Unexpected evaluation partition")
    completed = {}
    for split in ("calibration", "test"):
        indices = [case["index"] for case in saved["cases"] if case["split"] == split]
        if indices != expected[f"expected_{split}"][:len(indices)]:
            raise ValueError("Resume cases must follow the frozen partition order without duplicates")
        completed[f"expected_{split}"] = indices
    has_tests = bool(completed["expected_test"])
    if has_tests and completed["expected_calibration"] != expected["expected_calibration"]:
        raise ValueError("Testing cannot precede completed calibration")
    has_calibration = saved["calibration_enabled"] and "calibration_sha256" in saved
    if saved["calibration_enabled"] and has_tests and not has_calibration:
        raise ValueError("Saved test intervals require a verified calibration archive")
    if has_calibration and completed["expected_calibration"] != expected["expected_calibration"]:
        raise ValueError("Saved calibration must contain the complete frozen partition")
    # Validate the saved subset without certifying or rewriting the unfinished run.
    validate_results(directory, record=dict(saved, status="complete", **completed,
                     calibration_enabled=has_calibration))
    return saved


def evaluate_uq(model_directory: Path, source: Path, output: Path, *, calibrate=True, dt=None,
                sample_batch_size=DEFAULT_SAMPLE_BATCH_SIZE, chunk_frames=10, samples=None, alpha=None, resume=False,
                dropout_keys=None) -> dict:
    if alpha is not None and alpha != INTERVAL_ALPHA:
        raise ValueError("The 2D example requires 95% intervals: alpha must be 0.05")
    if sample_batch_size < 1 or chunk_frames < 1:
        raise ValueError("Evaluation batch and chunk sizes must be positive")
    runtime_record = verify_runtime()
    manifest = load_collection(source)
    reference = reference_config(manifest["config"])
    model, params, mesh, saved = load_model(model_directory, source)
    verify_reference_identity(saved, manifest)
    model.config = replace(model.config, uq_samples=model.config.uq_samples if samples is None else samples,
                           cp_alpha=INTERVAL_ALPHA)
    if calibrate and (saved["kind"] != "epinet" or manifest["mesh"]["sha256"] != saved["mesh"]["sha256"]):
        raise ValueError("CP-STD is restricted to the Epinet training mesh")
    if manifest["mesh"]["sha256"] != saved["mesh"]["sha256"] and dt is None:
        raise ValueError("Target-mesh evaluation requires an explicit integration dt")
    required_splits = {"calibration", "test"} if calibrate else {"test"}
    if not required_splits <= set(manifest["included_splits"]):
        raise ValueError("Missing reference splits for the requested evaluation")
    previous = None
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError(output)
        previous = json.loads((output/"manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    active, groups = field_masks(mesh)
    record = dict(schema=SCHEMA, state_convention=STATE_CONVENTION, status="running", model=str(Path(model_directory).resolve()),
                  temperature_representation=TEMPERATURE_REPRESENTATION,
                  evaluation_source_sha256=checksum(Path(__file__)),
                  method=saved["method"], num_train_trajectories=len(manifest["splits"]["train"]),
                  checkpoint_sha256=saved["checkpoint_sha256"], source=str(Path(source).resolve()),
                  source_sha256=checksum(Path(source)/"manifest.json"), runtime=runtime_record,
                  reference_config=manifest["config"],
                  geometry=previous["geometry"] if previous is not None else save_geometry(output, mesh),
                  samples=getattr(model, "ensemble_size", model.config.uq_samples),
                  calibration_enabled=calibrate, alpha=model.config.cp_alpha,
                  uncalibrated_alpha=model.config.cp_alpha, fields=list(FIELDS), cases=[],
                  accuracy_fields=list(ACCURACY_FIELDS),
                  accuracy_source_sha256=checksum(Path(__file__).with_name("rollout.py")),
                  score_estimator=SCORE_ESTIMATOR, training_mesh=saved["mesh"],
                  testing_mesh=manifest["mesh"], dt=model.config.rollout_dt if dt is None else dt,
                  expected_calibration=manifest["splits"]["calibration"] if calibrate else [],
                  expected_test=manifest["splits"]["test"])
    if previous is not None:
        previous = load_resumable_results(output, record)
        record["cases"] = previous["cases"]
        record["resumed_case_indices"] = [case["index"] for case in previous["cases"]]
        record["execution_history"] = previous.get("execution_history", []) + [dict(
            completed_cases=len(previous["cases"]), sample_batch_size=previous.get("sample_batch_size"),
            chunk_frames=previous.get("chunk_frames"), manifest_sha256=checksum(output/"manifest.json"))]
        if "calibration_sha256" in previous:
            record["calibration_sha256"] = previous["calibration_sha256"]
    record["sample_batch_size"] = sample_batch_size
    record["chunk_frames"] = chunk_frames
    write_json(output/"manifest.json", record)
    qhat = None
    scores = []
    evaluators = {}
    key = jax.random.PRNGKey(model.config.seed)
    completed = {(case["split"], case["index"]) for case in record["cases"]}
    try:
        for split in (("calibration", "test") if calibrate else ("test",)):
            for index in manifest["splits"][split]:
                if (split, index) in completed:
                    if split == "calibration":
                        with np.load(output/f"calibration_{index:03d}.npz", allow_pickle=False) as saved_case:
                            centered = centered_statistics(saved_case, groups[-1])
                            scores.append(calibration_scores(centered["reference"], centered["mean"],
                                          saved_case["std"], saved_case["std_floor"], active))
                    continue
                arrays = load_case(source, manifest, index)
                result = predict_distribution(model, params, mesh, arrays,
                    jnp.asarray(manifest["amplitudes"][index], jnp.float32), key=jax.random.fold_in(key, index+10000),
                    samples=record["samples"], dt=record["dt"], batch_size=sample_batch_size,
                    chunk_frames=chunk_frames, failed_path=output/f"failed_{split}_{index:03d}.npz", evaluators=evaluators,
                    dropout_keys=None if dropout_keys is None else dropout_keys[f"{split}_{index:03d}"])
                centered = centered_statistics(result, groups[-1])
                if split == "calibration":
                    scores.append(calibration_scores(centered["reference"], centered["mean"],
                                  result["std"], result["std_floor"], active))
                if qhat is not None:
                    radius = qhat*np.maximum(result["std"], result["std_floor"])
                    intervals = dict(lower_calibrated=centered["mean"]-radius, upper_calibrated=centered["mean"]+radius)
                    centered.update(intervals)
                    result.update(absolute_statistics(intervals, groups[-1], reference.material.reference_temperature))
                path = output/f"{split}_{index:03d}.npz"
                np.savez_compressed(path, **result)
                metrics = accuracy_metrics(centered["mean"], centered["reference"], groups,
                                           reference.material.reference_temperature, temperature_increment=True)
                low = centered.get("lower_calibrated", centered["lower"])
                high = centered.get("upper_calibrated", centered["upper"])
                coverage = [float(np.mean((centered["reference"][1:, group] >= low[1:, group]) &
                                          (centered["reference"][1:, group] <= high[1:, group]), dtype=np.float32)) for group in groups]
                item = dict(split=split, index=index, file=path.name, sha256=checksum(path), **metrics,
                            coverage=coverage, field_crps=result["field_crps"].tolist(), energy_score=float(result["energy_score"]),
                            elapsed_seconds=float(result["elapsed_seconds"]),
                            maximum_energy_work_error=float(result["maximum_energy_work_error"]),
                            minimum_entropy_increment=float(result["minimum_entropy_increment"]))
                record["cases"].append(item)
                write_json(output/"manifest.json", record)
                print(json.dumps(item), flush=True)
            if split == "calibration":
                score_array = np.stack(scores).astype(np.float32)
                qhat = conformal_quantile(score_array, model.config.cp_alpha)
                if previous is not None and previous.get("calibration_sha256"):
                    with np.load(output/"calibration.npz", allow_pickle=False) as saved_calibration:
                        np.testing.assert_array_equal(qhat, saved_calibration["qhat"])
                np.savez_compressed(output/"calibration.npz", scores=score_array, qhat=qhat, active=active,
                                    indices=np.asarray(manifest["splits"]["calibration"], np.int32), alpha=np.float32(model.config.cp_alpha))
                record["calibration_sha256"] = checksum(output/"calibration.npz")
                write_json(output/"manifest.json", record)
        record["status"] = "complete"
        write_json(output/"manifest.json", record)
        validate_results(output)
    except Exception as error:
        record.update(status="failed", error=str(error))
        write_json(output/"manifest.json", record)
        raise
    return record


def validate_results(directory: Path, *, record: dict | None = None, for_replay=False) -> dict:
    if record is None:
        record = json.loads((directory/"manifest.json").read_text())
    if (record.get("schema") != SCHEMA or record.get("state_convention") != STATE_CONVENTION
            or record.get("status") != "complete"):
        raise ValueError("Only complete evaluations can be scored or plotted")
    if record.get("accuracy_fields") != list(ACCURACY_FIELDS):
        raise ValueError("Stale accuracy report: refresh saved results to use absolute-temperature field RL2E")
    if for_replay and record.get('method') == 'epinet' and 'temperature_representation' not in record:
        increment_statistics = False
    else:
        increment_statistics = temperature_increment_statistics(record)
    cfg = reference_config(record["reference_config"])
    nt = integer_ratio(cfg.end_time, cfg.output_dt)+1
    expected_time = np.linspace(0, cfg.end_time, nt, dtype=np.float32)
    if checksum(directory/record["geometry"]["file"]) != record["geometry"]["sha256"]:
        raise ValueError("Geometry checksum mismatch")
    with np.load(directory/record["geometry"]["file"], allow_pickle=False) as saved_mesh:
        mesh = Mesh(**{name: saved_mesh[name] for name in Mesh.__dataclass_fields__})
    expected_shape = (nt, 2*mesh.n_nodes+3*mesh.n_quad)
    _, groups = field_masks(mesh)
    thermal = groups[-1]
    configured = make_mesh(cfg, dtype=np.float32)
    if any(not np.array_equal(getattr(mesh, name), getattr(configured, name)) for name in Mesh.__dataclass_fields__):
        raise ValueError("Evaluation geometry differs from the configured reference mesh")
    for split in ("calibration", "test"):
        expected = record[f"expected_{split}"]
        cases = [case for case in record["cases"] if case["split"] == split]
        if sorted(case["index"] for case in cases) != sorted(expected):
            raise ValueError("Every requested trajectory must be present exactly once")
        for case in cases:
            metrics = np.asarray([*case["field_rl2e"], case["temperature_rise_rl2e"],
                                  case["absolute_temperature_rl2e"], case["temperature_rmse_kelvin"]], np.float32)
            if (metrics.shape != (len(ACCURACY_FIELDS)+3,) or not np.isfinite(metrics).all()
                    or np.any(metrics < 0) or case["field_rl2e"][-1] != case["absolute_temperature_rl2e"]):
                raise ValueError("Invalid absolute-temperature accuracy report")
            path = directory/case["file"]
            if checksum(path) != case["sha256"]:
                raise ValueError("Evaluation checksum mismatch")
            with np.load(path, allow_pickle=False) as saved:
                if int(saved["samples"]) != record["samples"]:
                    raise ValueError("Incorrect predictive sample count")
                if saved["reference"].shape != expected_shape:
                    raise ValueError("Result archive does not contain the full reference grid")
                np.testing.assert_allclose(saved["time"], expected_time, rtol=2e-7, atol=1e-12)
                for name in ("mean", "std", "lower", "upper", "reference"):
                    if saved[name].dtype != np.float32 or not np.isfinite(saved[name]).all():
                        raise ValueError("Incomplete or nonfinite float32 results")
                    if saved[name].shape != saved["reference"].shape or len(saved[name]) != len(saved["time"]):
                        raise ValueError("Result/reference time or field shape mismatch")
                if np.any(saved["std"] < 0) or np.any(saved["lower"] > saved["upper"]):
                    raise ValueError("Invalid standard deviations or intervals")
                if increment_statistics:
                    origin = saved["temperature_origin"]
                    if (origin.dtype != np.float32 or origin.shape != ()
                            or origin != np.float32(cfg.material.reference_temperature)):
                        raise ValueError("Invalid temperature origin")
                    for name in STATISTIC_FIELDS:
                        if name in saved:
                            increments = saved[f"temperature_increment_{name}"]
                            if (increments.dtype != np.float32 or increments.shape != (nt, mesh.n_quad)
                                    or not np.isfinite(increments).all()):
                                raise ValueError(f"Invalid temperature-increment statistics: {name}")
                            np.testing.assert_array_equal(saved[name][:, thermal], increments+origin)
                    centered = centered_statistics(saved, thermal)
                    for lower, upper in (("lower", "upper"), ("lower_calibrated", "upper_calibrated")):
                        if lower in centered and np.any(centered[lower] > centered[upper]):
                            raise ValueError("Invalid temperature-increment interval ordering")
                if split == "calibration":
                    floor = saved["std_floor"]
                    if (floor.dtype != np.float32 or floor.shape != expected_shape[1:]
                            or not np.isfinite(floor).all() or np.any(floor <= 0)):
                        raise ValueError("Invalid standard-deviation floor for calibration")
                if "raw_coverage_levels" in saved:
                    np.testing.assert_array_equal(saved["raw_coverage_levels"], np.asarray(RAW_COVERAGE_LEVELS, np.float32))
                    for name in ("raw_coverage_by_level", "raw_mean_width_by_level"):
                        values = saved[name]
                        if (values.dtype != np.float32 or values.shape != (len(RAW_COVERAGE_LEVELS), len(FIELDS))
                                or not np.isfinite(values).all() or np.any(values < 0)
                                or np.any(np.diff(values, axis=0) < -1e-6)):
                            raise ValueError("Invalid empirical interval diagnostics")
                    if np.any(saved["raw_coverage_by_level"] > 1):
                        raise ValueError("Empirical coverage cannot exceed one")
                for name in ("field_crps", "energy_score", "thermodynamics_mean", "boundary_work_mean"):
                    if saved[name].dtype != np.float32 or not np.isfinite(saved[name]).all():
                        raise ValueError(f"Missing or invalid float32 statistics: {name}")
                if saved["field_crps"].shape != (len(FIELDS),) or saved["energy_score"].shape != ():
                    raise ValueError("Invalid score shapes")
                np.testing.assert_allclose(saved["field_crps"], case["field_crps"], rtol=2e-6, atol=0)
                np.testing.assert_allclose(saved["energy_score"], case["energy_score"], rtol=2e-6, atol=0)
                if record.get("score_estimator") == SCORE_ESTIMATOR:
                    observed = saved["energy_observation_squared_distances"]
                    paired = saved["energy_pair_squared_distances"]
                    for distances, shape in ((observed, (record["samples"],)),
                                             (paired, (record["samples"], record["samples"]))):
                        if (distances.shape != shape or distances.dtype != np.float32
                                or not np.isfinite(distances).all() or np.any(distances < 0)):
                            raise ValueError("Invalid full-rollout energy-score distances")
                    np.testing.assert_array_equal(np.diag(paired), 0)
                    np.testing.assert_allclose(paired, paired.T, rtol=2e-6, atol=0)
                    np.testing.assert_allclose(saved["energy_score"], energy_score_from_sums(observed, paired),
                                               rtol=2e-6, atol=0)
                if saved["thermodynamics_mean"].shape != (len(saved["time"]), 2) or saved["boundary_work_mean"].shape != saved["time"].shape:
                    raise ValueError("Incomplete thermodynamic histories")
                if record["calibration_enabled"] and split == "test":
                    if "lower_calibrated" not in saved or "upper_calibrated" not in saved:
                        raise ValueError("Missing calibrated prediction intervals")
                    for name in ("lower_calibrated", "upper_calibrated"):
                        if (saved[name].dtype != np.float32 or saved[name].shape != saved["reference"].shape
                                or not np.isfinite(saved[name]).all()):
                            raise ValueError("Invalid calibrated intervals")
                    if np.any(saved["lower_calibrated"] > saved["upper_calibrated"]):
                        raise ValueError("Invalid calibrated interval ordering")
    if record["calibration_enabled"]:
        if checksum(directory/"calibration.npz") != record["calibration_sha256"]:
            raise ValueError("Calibration checksum mismatch")
        with np.load(directory/"calibration.npz", allow_pickle=False) as saved:
            if saved["alpha"] != np.float32(record["alpha"]):
                raise ValueError("Calibration alpha differs from the evaluation manifest")
            if (saved["scores"].dtype != np.float32 or saved["qhat"].dtype != np.float32
                    or not np.isfinite(saved["scores"]).all() or not np.isfinite(saved["qhat"]).all()
                    or np.any(saved["scores"] < 0) or np.any(saved["qhat"] < 0)):
                raise ValueError("Invalid calibration arrays")
            np.testing.assert_array_equal(saved["indices"], record["expected_calibration"])
            if (saved["qhat"].shape != expected_shape
                    or saved["scores"].shape != (len(record["expected_calibration"]), *expected_shape)):
                raise ValueError("Incomplete calibration score grid")
    return record


def refresh_accuracy_report(directory: Path) -> dict:
    """Recompute a finished report using its unrounded thermal statistics."""
    directory = Path(directory)
    record = json.loads((directory/"manifest.json").read_text())
    if (record.get("schema") != SCHEMA or record.get("state_convention") != STATE_CONVENTION
            or record.get("status") not in ("passed", "complete")):
        raise ValueError("Only finished, valid predictions can have their accuracy report refreshed")
    source = Path(record["source"])/"manifest.json"
    if checksum(source) != record["source_sha256"]:
        raise ValueError("Evaluation reference manifest changed")
    is_uq = "expected_test" in record
    reference = reference_config(record["reference_config"] if is_uq else json.loads(source.read_text())["config"])
    if checksum(directory/record["geometry"]["file"]) != record["geometry"]["sha256"]:
        raise ValueError("Geometry checksum mismatch")
    with np.load(directory/record["geometry"]["file"], allow_pickle=False) as saved_mesh:
        mesh = Mesh(**{name: saved_mesh[name] for name in Mesh.__dataclass_fields__})
    _, groups = field_masks(mesh)
    cases = record["cases"] if is_uq else [record]
    for case in cases:
        archive = directory/(case["file"] if is_uq else "trajectory.npz")
        expected_checksum = case["sha256"] if is_uq else record["archive_sha256"]
        if checksum(archive) != expected_checksum:
            raise ValueError("Evaluation checksum mismatch")
        with np.load(archive, allow_pickle=False) as saved:
            centered = centered_statistics(saved, groups[-1])
            metrics = accuracy_metrics(centered["mean"], centered["reference"], groups,
                                       reference.material.reference_temperature, temperature_increment=True)
        if not is_uq:
            metrics["field_rl2e"] = dict(zip(ACCURACY_FIELDS, metrics["field_rl2e"], strict=True))
        case.update(metrics)
    record.update(reference_config=asdict(reference), accuracy_fields=list(ACCURACY_FIELDS),
                  accuracy_source_sha256=checksum(Path(__file__).with_name("rollout.py")))
    if is_uq:
        validate_results(directory, record=record)
    write_json(directory/"manifest.json", record)
    return record


def evaluate_released(
    method: str,
    data: Path,
    *,
    output: Path | None = None,
    samples: int | None = None,
    sample_batch_size: int = DEFAULT_SAMPLE_BATCH_SIZE,
    chunk_frames: int = 10,
) -> None:
    repository = Path(__file__).resolve().parents[4]
    meshes = {
        DEFAULT_DATA_ROOT.resolve(): 1.25e-7,
        (DEFAULT_DATA_ROOT.parent / "perforated_64x24").resolve(): 6.25e-8,
    }
    data = data.resolve()
    if data not in meshes:
        raise ValueError("Choose the bundled coarse or fine reference collection for released checkpoint replay.")
    model = repository / "checkpoints" / "viscoplastic_2d" / method
    output = output or repository / "artifacts/replay/viscoplastic_2d" / data.name / method
    count = 200 if samples is None else samples
    keys = None
    if method == "mc_dropout":
        # Reuse the finite draws retained for the published checkpoint and mesh.
        with np.load(model / f"{data.name}_draw_keys.npz", allow_pickle=False) as saved:
            if not 2 <= count <= min(len(saved[name]) for name in saved.files):
                raise ValueError("Select between 2 and 200 saved dropout draws.")
            keys = {name: saved[name][:count] for name in saved.files}
    if method == "deep_ensemble" and samples is not None:
        raise ValueError("Deep ensembles use their actual member count; omit --uq-num-samples.")
    evaluate_uq(
        model, data, output,
        calibrate=method == "epinet_half_normal" and data == DEFAULT_DATA_ROOT.resolve(),
        dt=meshes[data], sample_batch_size=sample_batch_size, chunk_frames=chunk_frames,
        samples=None if method == "deep_ensemble" else count, dropout_keys=keys,
    )
    print(output)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a released plate model on the coarse or refined mesh.")
    parser.add_argument("--method", default="epinet_half_normal",
                        choices=("epinet_half_normal", "epinet_exponential", "epinet_uniform", "mc_dropout", "deep_ensemble"))
    parser.add_argument("--mesh", choices=("coarse", "fine"), default="coarse")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = DEFAULT_DATA_ROOT if args.mesh == "coarse" else DEFAULT_DATA_ROOT.parent / "perforated_64x24"
    evaluate_released(args.method, data, output=args.output)


if __name__ == "__main__":
    main()
