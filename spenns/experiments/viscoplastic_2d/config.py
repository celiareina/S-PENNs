"""One seed and explicit physical, observation and integration settings."""

from dataclasses import asdict, dataclass, field
from functools import cache
import math
import os
from pathlib import Path

import numpy as np

from spenns.experiments import configure_cuda

ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_ROOT = ROOT/"models/runs/perforated_61"
SCHEMA = "antiplane_perzyna_perforated_v1"
FIELDS = ("u", "p", "eps_vp_xz", "eps_vp_yz", "theta")
ACCURACY_FIELDS = FIELDS
INTERVAL_ALPHA = 0.05
DEFAULT_SAMPLE_BATCH_SIZE = 256
STATE_CONVENTION = dict(state=["u", "p", "eps_vp", "theta"],
                        displacement="out_of_plane", momentum="canonical_nodal",
                        plastic_strain="tensor_xz_yz", temperature="absolute_kelvin")


def integer_ratio(duration: float, step: float) -> int:
    if not np.isfinite([duration, step]).all() or duration <= 0 or step <= 0:
        raise ValueError("Time intervals must be finite and positive")
    count = round(duration/step)
    if count < 1 or not np.isclose(count*step, duration, rtol=2e-6, atol=1e-12):
        raise ValueError(f"{duration} is not an integer multiple of {step}")
    return count


@dataclass(frozen=True)
class Material:
    rho: float = 7800.0
    shear_modulus: float = 210e9 / 2.6
    yield_stress: float = 250e6 / 3**0.5
    viscosity: float = 8e7 / 3
    heat_capacity: float = 1e5  # Volumetric heat capacity, J/(m^3 K).
    reference_temperature: float = 298.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class ReferenceConfig:
    angular_cells: int = 32
    radial_cells: int = 12
    radial_grading: float = 1.5
    length: float = 0.1
    hole_radius_ratio: float = 0.15
    end_time: float = 240e-6
    dt: float = 1.25e-7
    output_dt: float = 4e-6
    rest_time: float = 8e-6
    rise_time: float = 8.8e-5
    hold_time: float = 8e-6
    delay: float = 24e-6
    nominal_shear_yield_ratio: float = 0.8
    amplitude_min: float = 1.1  # Multipliers of nominal_amplitude.
    amplitude_max: float = 1.3
    seed: int = 24
    material: Material = field(default_factory=Material)

    def __post_init__(self) -> None:
        if self.angular_cells < 16 or self.angular_cells % 8 or self.radial_cells < 2:
            raise ValueError("Require at least 16 angular cells, divisible by 8, and two radial cells")
        for name in ("length", "end_time", "dt", "output_dt", "rest_time", "rise_time", "hold_time",
                     "delay", "nominal_shear_yield_ratio", "radial_grading"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.hole_radius_ratio < 0.5:
            raise ValueError("The centered circular hole must fit inside the square")
        if self.end_time < self.rest_time + 2*self.rise_time + self.hold_time + self.delay:
            raise ValueError("The observation horizon must include both complete pulses")
        if not (math.isfinite(self.amplitude_min) and math.isfinite(self.amplitude_max)
                and 0 < self.amplitude_min < self.amplitude_max):
            raise ValueError("Loading amplitude multipliers must have finite positive increasing bounds")

    @property
    def nominal_amplitude(self) -> float:
        return self.nominal_shear_yield_ratio*self.material.yield_stress/self.material.shear_modulus/math.sqrt(2)

    @property
    def mesh_name(self) -> str:
        return f"perforated_{self.angular_cells}x{self.radial_cells}"


DEFAULT_DATA_ROOT = ROOT/"data"/ReferenceConfig().mesh_name


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 24
    width: int = 30
    layers: int = 2
    base_epochs: int = 5000
    epinet_epochs: int = 1000
    learning_rate: float = 0.003
    weight_decay: float = 0.01
    epinet_learning_rate: float = 0.003
    epinet_weight_decay: float = 0.01
    batch_size: int | None = None  # None evaluates the entire split in one batch.
    validation_interval: int = 100
    retained_stride: int = 1
    index_dim: int = 5
    epinet_width: int = 10
    index_distribution: str = "half_normal"
    index_bound: float = 5.0
    prior_scale: float = 0.1
    ensemble_members: int = 20
    dropout_rate: float = 0.01
    uq_samples: int = 200
    rollout_dt: float = 1.25e-7
    cp_alpha: float = INTERVAL_ALPHA

    def __post_init__(self):
        for name in ("width", "layers", "base_epochs", "epinet_epochs", "validation_interval",
                     "retained_stride", "index_dim", "epinet_width", "ensemble_members", "uq_samples"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("learning_rate", "epinet_learning_rate", "index_bound", "rollout_dt"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size must be positive or None for full-batch training")
        for name in ("weight_decay", "epinet_weight_decay"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.prior_scale) or self.prior_scale < 0:
            raise ValueError("The convex prior requires a finite nonnegative scale")
        if not 0 < self.dropout_rate < 1:
            raise ValueError("Dropout rate must lie in (0, 1)")
        if self.cp_alpha != INTERVAL_ALPHA:
            raise ValueError("The 2D example requires 95% intervals: cp_alpha must be 0.05")
        if self.index_distribution not in ("uniform", "exponential", "half_normal"):
            raise ValueError("Only nonnegative epistemic distributions preserve force convexity")


def reference_config(values: dict) -> ReferenceConfig:
    values = dict(values)
    values["material"] = Material(**values["material"])
    return ReferenceConfig(**values)


def _configure_xla_flags() -> None:
    """Retain the training workaround; allow separately verified inference fusion."""
    # JAX 0.4.35 aborts in gpu_performance_model_base.cc:378 on the rate-loss gradient.
    flags = os.environ.get("XLA_FLAGS", "")
    prefix = "--xla_disable_hlo_passes="
    existing = next((flag for flag in flags.split() if flag.startswith(prefix)), None)
    passes = [] if existing is None else existing[len(prefix):].split(",")
    inference_fusion = os.environ.get("SPENNS_INFERENCE_FUSION", "0")
    if inference_fusion not in ("0", "1"):
        raise ValueError("SPENNS_INFERENCE_FUSION must be 0 or 1")
    if inference_fusion == "1":
        passes = [name for name in passes if name != "multi_output_fusion"]
    elif "multi_output_fusion" not in passes:
        passes.append("multi_output_fusion")
    replacement = prefix + ",".join(passes) if passes else ""
    if existing is None:
        os.environ["XLA_FLAGS"] = (flags + " " + replacement).strip()
    else:
        os.environ["XLA_FLAGS"] = flags.replace(existing, replacement, 1)


@cache
def enforce_gpu0_only_environment() -> None:
    """Configure the model backend before importing JAX in a GPU workflow."""
    _configure_xla_flags()
    configure_cuda("0")
    # Reuse the large preparation/training buffers without BFC region fragmentation.
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.98")
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"

    import jax

    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update(
        "jax_compilation_cache_dir",
        os.environ.get("JAX_COMPILATION_CACHE_DIR", str(Path.home() / ".cache/spenns/jax")),
    )


def verify_runtime() -> dict:
    enforce_gpu0_only_environment()
    import jax
    import jax.numpy as jnp

    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != "gpu" or devices[0].id != 0:
        raise RuntimeError(f"Require GPU 0 only; found {devices}")
    if jax.config.x64_enabled:
        raise RuntimeError("Model computations require float32")
    host = np.float32(1.0001) + np.arange(128**2, dtype=np.float32).reshape(128, 128) % 4 * np.float32(0.0001)
    result = jax.jit(lambda x: x @ x.T)(jnp.asarray(host)).block_until_ready()
    if result.dtype != jnp.float32 or not np.allclose(result, host @ host.T, rtol=4e-6, atol=0):
        raise RuntimeError("GPU float32 matrix-product probe failed")
    return {
        "jax": jax.__version__,
        "device": devices[0].device_kind,
        "physical_gpu": 0,
        "dtype": "float32",
        "x64": False,
        "preallocation": False,
        "allocator": os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"],
        "memory_fraction": float(os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]),
        "matmul_precision": "highest",
        "xla_flags": os.environ["XLA_FLAGS"],
        "inference_fusion": os.environ.get("SPENNS_INFERENCE_FUSION", "0") == "1",
    }


def assert_float32(tree) -> None:
    from jax.tree_util import tree_leaves

    for value in tree_leaves(tree):
        if hasattr(value, "dtype") and np.issubdtype(value.dtype, np.floating) and value.dtype != np.float32:
            raise TypeError(f"Expected float32, found {value.dtype}")


if __name__ == "__main__":
    import argparse
    import json

    argparse.ArgumentParser(description="Verify the GPU and float32 settings for the plate model.").parse_args()
    print(json.dumps(verify_runtime(), indent=2))
