"""Retain observations first, then differentiate; fit scales on training only."""

from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .config import SCHEMA, STATE_CONVENTION, TrainingConfig, reference_config, integer_ratio
from .data.fem import Mesh, make_mesh
from spenns.uq.artifacts import checksum, write_json

DERIVATIVE_TARGETS = dict(source="retained_snapshots", method="finite_difference", orders=dict(p=4, eps_vp=2, theta=2))


def load_collection(directory: Path) -> dict:
    directory = Path(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    if (manifest.get("schema") != SCHEMA or manifest.get("status") != "complete"
            or manifest.get("state_convention") != STATE_CONVENTION):
        raise ValueError("Require a complete anti-plane Perzyna reference collection")
    ids = [case["index"] for case in manifest["cases"]]
    split_ids = [index for values in manifest["splits"].values() for index in values]
    included = manifest["included_splits"]
    if not included or len(set(included)) != len(included) or set(included)-manifest["splits"].keys():
        raise ValueError("Invalid collection split scope")
    expected = sorted(index for split in included for index in manifest["splits"][split])
    if sorted(ids) != expected or sorted(split_ids) != list(range(len(manifest["amplitudes"]))):
        raise ValueError("Cases must cover their declared splits exactly once")
    load_mesh(directory, manifest)
    for case in manifest["cases"]:
        path = directory/case["file"]
        if path.parent.resolve() != directory.resolve() or checksum(path) != case["sha256"]:
            raise ValueError(f"Reference checksum/path mismatch: {path}")
    return manifest


def load_mesh(directory: Path, manifest: dict, *, dtype=np.float32) -> Mesh:
    """Load the checksummed geometry used by the reference solver."""
    path = Path(directory)/manifest["mesh"]["file"]
    if path.parent.resolve() != Path(directory).resolve() or checksum(path) != manifest["mesh"]["sha256"]:
        raise ValueError("Reference mesh checksum/path mismatch")
    with np.load(path, allow_pickle=False) as saved:
        mesh = Mesh(**dict(saved))
    expected = make_mesh(reference_config(manifest["config"]))
    for name in Mesh.__dataclass_fields__:
        if not np.array_equal(getattr(mesh, name), getattr(expected, name)):
            raise ValueError(f"Saved mesh differs from configured geometry: {name}")
    if (mesh.n_nodes != manifest["mesh"]["nodes"] or mesh.n_quad != manifest["mesh"]["quadrature_points"]
            or mesh.n_quad//4 != manifest["mesh"]["elements"]):
        raise ValueError("Mesh dimensions differ from the reference manifest")
    arrays = {}
    for name in Mesh.__dataclass_fields__:
        value = getattr(mesh, name)
        arrays[name] = value.astype(dtype) if value.dtype.kind == "f" else value
    return Mesh(**arrays)


def load_case(directory: Path, manifest: dict, index: int) -> dict:
    case = next(case for case in manifest["cases"] if case["index"] == index)
    with np.load(Path(directory)/case["file"], allow_pickle=False) as saved:
        arrays = {name: np.asarray(value, np.float32) for name, value in saved.items()}
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError(f"Nonfinite reference case {index}")
    cfg = reference_config(manifest["config"])
    nt, nn, nq = len(arrays["time"]), manifest["mesh"]["nodes"], manifest["mesh"]["quadrature_points"]
    expected_times = np.linspace(0, cfg.end_time, integer_ratio(cfg.end_time, cfg.output_dt)+1, dtype=np.float32)
    if nt != len(expected_times) or not np.allclose(arrays["time"], expected_times, rtol=2e-7, atol=1e-12):
        raise ValueError("Reference archive must contain the complete configured time grid")
    expected = dict(u=(nt, nn), p=(nt, nn), eps_vp=(nt, nq, 2), theta=(nt, nq))
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"Unexpected shape for {name}: {arrays[name].shape}, expected {shape}")
    if nt < 3 or arrays["time"][0] != 0 or np.any(np.diff(arrays["time"]) <= 0):
        raise ValueError("Reference times must start at zero and strictly increase")
    if np.any(arrays["theta"] <= 0) or not np.all(arrays["theta"][0] == np.float32(cfg.material.reference_temperature)):
        raise ValueError("Reference theta must be absolute temperature with the configured initial value")
    return arrays


def finite_difference_rates(values: np.ndarray, time: np.ndarray, *, order: int = 2) -> np.ndarray:
    values, time = np.asarray(values, np.float32), np.asarray(time, np.float32)
    if time.ndim != 1 or len(time) < 3 or values.shape[0] != len(time):
        raise ValueError("Need at least three retained states with matching timestamps")
    if not np.isfinite(values).all() or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Finite states and strictly increasing timestamps required")
    # Differentiate increments to avoid cancellation of nonzero constant fields.
    increments = values-values[:1]
    if order == 2:
        return np.asarray(np.gradient(increments, time, axis=0, edge_order=2), np.float32)
    if order != 4:
        raise ValueError("Finite-difference order must be two or four")
    step = (time[-1]-time[0])/np.float32(len(time)-1)
    if len(time) < 5 or not np.allclose(np.diff(time), step, rtol=1e-5, atol=0):
        raise ValueError("Fourth-order rates require at least five uniformly spaced retained states")
    weights = np.asarray([[-25, 48, -36, 16, -3], [-3, -10, 18, -6, 1],
                          [1, -8, 0, 8, -1], [-1, 6, -18, 10, 3],
                          [3, -16, 36, -48, 25]], np.float32)/np.float32(12)
    rates = np.empty_like(increments)
    for index in range(len(time)):
        start = min(max(index-2, 0), len(time)-5)
        rates[index] = np.einsum("i,i...->...", weights[index-start], increments[start:start+5])/step
    return rates


def features(arrays: dict, mesh: Mesh, rho: float) -> np.ndarray:
    strain = mesh.strain(arrays["u"])
    momentum_density = mesh.interpolate(np.float32(rho)*arrays["p"]/mesh.mass)
    return np.concatenate((strain, momentum_density[..., None], arrays["eps_vp"],
                           arrays["theta"][..., None]), axis=-1).astype(np.float32)


def retained_frames(arrays: dict, mesh: Mesh, rho: float, stride: int, trajectory_id: int) -> dict:
    if stride < 1:
        raise ValueError("Retained stride must be positive")
    selected = np.arange(0, len(arrays["time"]), stride)
    if len(selected) < 5:
        raise ValueError("Need five retained observations for fourth-order momentum rates")
    retained = {name: value[selected] for name, value in arrays.items()}
    rates = {name: finite_difference_rates(retained[name], retained["time"], order=DERIVATIVE_TARGETS["orders"][name])
             for name in ("p", "eps_vp", "theta")}
    return dict(features=features(retained, mesh, rho),
                momentum_rate=(rates["p"]*np.float32(rho)/mesh.mass).astype(np.float32),
                internal_rate=np.concatenate((rates["eps_vp"], rates["theta"][..., None]), axis=-1),
                trajectory_ids=np.full(len(selected), trajectory_id, np.int32))


def training_scales(train: dict, mesh: Mesh, shear_modulus: float) -> dict:
    x = train["features"]
    # Center before reduction so the absolute Kelvin offset does not pollute
    # float32 means and variances over millions of quadrature observations.
    origin = x[0, 0]
    centered = x-origin
    mean = origin+np.mean(centered, axis=(0, 1), dtype=np.float32)
    std = np.std(centered, axis=(0, 1), dtype=np.float32)
    target = np.concatenate((np.std(train["momentum_rate"][:, ~mesh.boundary], dtype=np.float32)[None],
                             np.std(train["internal_rate"], axis=(0, 1), dtype=np.float32)))
    if not np.isfinite(std).all() or not np.isfinite(target).all() or np.any(std <= 0) or np.any(target <= 0):
        raise ValueError("Training data must excite both shear components, momentum and plastic heating")
    energy = np.float32(4*shear_modulus)*np.sum(std[:2]**2, dtype=np.float32)
    return dict(mean=mean.tolist(), std=std.tolist(), target_std=target.tolist(), energy=float(energy))


def prepare_data(source: Path, destination: Path, cfg: TrainingConfig) -> dict:
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Prepared directory already contains data: {destination}")
    manifest = load_collection(source)
    ref = reference_config(manifest["config"])
    if ref.seed != cfg.seed:
        raise ValueError("Reference and training must use the same configured master seed")
    if not {"train", "validation"} <= set(manifest["included_splits"]):
        raise ValueError("Preparation requires training and validation reference trajectories")
    mesh = load_mesh(source, manifest)
    destination.mkdir(parents=True, exist_ok=True)
    prepared = {}
    for split in ("train", "validation"):
        frames = [retained_frames(load_case(source, manifest, i), mesh, ref.material.rho, cfg.retained_stride, i)
                  for i in manifest["splits"][split]]
        arrays = {name: np.concatenate([frame[name] for frame in frames]) for name in frames[0]}
        if split == "train":
            scales = training_scales(arrays, mesh, ref.material.shear_modulus)
        path = destination/f"{split}.npz"
        np.savez_compressed(path, **arrays)
        prepared[split] = dict(frames=len(arrays["features"]), sha256=checksum(path))
    metadata = dict(schema=SCHEMA, state_convention=STATE_CONVENTION,
                    source=str(Path(source).resolve()), source_sha256=checksum(Path(source)/"manifest.json"),
                    config=asdict(cfg), reference_config=manifest["config"], splits=manifest["splits"], mesh=manifest["mesh"],
                    derivative_targets=DERIVATIVE_TARGETS, scales=scales,
                    arrays=prepared, status="complete")
    write_json(destination/"manifest.json", metadata)
    return metadata


def load_prepared(directory: Path) -> tuple[dict, dict]:
    directory = Path(directory)
    metadata = json.loads((directory/"manifest.json").read_text())
    if (metadata.get("schema") != SCHEMA or metadata.get("status") != "complete"
            or metadata.get("state_convention") != STATE_CONVENTION
            or metadata.get("derivative_targets") != DERIVATIVE_TARGETS):
        raise ValueError("Stale derivative targets or incompatible prepared data")
    if checksum(Path(metadata["source"])/"manifest.json") != metadata["source_sha256"]:
        raise ValueError("Prepared reference manifest changed")
    arrays = {}
    for split in ("train", "validation"):
        path = directory/f"{split}.npz"
        if checksum(path) != metadata["arrays"][split]["sha256"]:
            raise ValueError("Prepared data checksum mismatch")
        with np.load(path, allow_pickle=False) as saved:
            arrays[split] = dict(saved)
        if any(value.dtype != np.float32 for name, value in arrays[split].items() if name != "trajectory_ids"):
            raise TypeError("Prepared model arrays must be float32")
        if any(not np.isfinite(value).all() for value in arrays[split].values()):
            raise ValueError("Nonfinite prepared data")
    return arrays, metadata


def prepare(source: Path, directory: Path, config: TrainingConfig):
    if not (directory/"manifest.json").exists():
        prepare_data(source, directory, config)
    arrays, metadata = load_prepared(directory)
    if metadata["source"] != str(source.resolve()) or metadata["config"]["retained_stride"] != config.retained_stride:
        raise ValueError("Prepared data does not match source or retained observation grid")
    if metadata["config"]["seed"] != config.seed:
        raise ValueError("Prepared data must use the same master seed")
    return arrays, metadata
