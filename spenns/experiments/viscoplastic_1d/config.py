from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
import os
from pathlib import Path

from spenns.experiments import configure_cuda, single_cuda_device as get_gpu0_device


DISTRIBUTIONS = ("half_normal", "uniform", "exponential")
METHODS = ("spenns", "deep_ensemble", "mc_dropout")


def method_directory(method: str, distribution: str = "half_normal") -> str:
    if method not in METHODS:
        raise ValueError(f"Unsupported method: {method}")
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"Unsupported epistemic distribution: {distribution}")
    return f"spenns_{distribution}" if method == "spenns" else method


@dataclass(frozen=True)
class BaseTrainingConfig:
    seed: int = 24
    num_train_trajectories: int = 70
    hidden_dim: int = 30
    energy_hidden_layers: int = 2
    poisson_hidden_layers: int = 2
    entropy_blocks: int = 2
    learning_rate: float = 3e-3
    epochs: int = 10000
    validation_interval: int = 1000
    compute_diagnostics: bool = False
    optimizer: str = "soap"
    integration_scheme: str = "rk4"  # options: forward_euler, rk4, verlet, implicit_midpoint
    float_precision: str = "float32"

    def __post_init__(self) -> None:
        if self.validation_interval < 1:
            raise ValueError("Validation interval must be positive.")
        if self.float_precision != "float32":
            raise ValueError("This example only supports float32.")
        if min(self.epochs, self.hidden_dim) < 1:
            raise ValueError("Training epochs and width must be positive.")


@dataclass(frozen=True)
class EpinetTrainingConfig:
    seed: int = 24
    prior_scaler: float = 0.1
    use_zero_init_for_learnable: bool = True
    epinet_epochs: int = 1000
    epinet_lr: float = 3e-3
    optimizer: str = "soap"
    weight_decay: float = 1e-2
    epistemic_idx_dim: int = 5
    epinet_dim: int = 10
    epistemic_idx_distribution: str = "half_normal"  # options: normal, half-normal, uniform, exponential

@dataclass(frozen=True)
class DeepEnsembleConfig:
    num_members: int = 20
    member_data_fraction: float = 1.0
    member_seed_stride: int = 8888
    member_hidden_dims: tuple[int, ...] = (20, 25, 30)

    def __post_init__(self) -> None:
        if self.num_members < 2 or not self.member_hidden_dims or min(self.member_hidden_dims) < 1:
            raise ValueError("Require at least two ensemble members and positive widths.")
        if self.member_data_fraction != 1.0:
            raise ValueError("The comparison uses all training trajectories for every member.")


@dataclass(frozen=True)
class MCDropoutConfig:
    dropout_rate: float = 0.1
    epochs: int = 10000

    def __post_init__(self) -> None:
        if not 0 < self.dropout_rate < 1 or self.epochs < 1:
            raise ValueError("Require positive epochs and a dropout rate in (0, 1).")


@dataclass(frozen=True)
class BenchmarkConfig:
    uq_num_samples: int = 2000
    eval_sample_index: int = 0
    sample_batch_size: int = 2000
    trajectory_batch_size: int = 1

    def __post_init__(self) -> None:
        if self.uq_num_samples < 2:
            raise ValueError("At least two predictive samples are required.")
        if min(self.sample_batch_size, self.trajectory_batch_size) < 1:
            raise ValueError("Batch sizes must be positive.")


@dataclass(frozen=True)
class CPSTDConfig:
    enabled: bool = False
    alpha: float = 0.05
    residual_quantile_lo: float = 0.025
    residual_quantile_hi: float = 0.975

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha) or not 0 < self.alpha < 1:
            raise ValueError("CP-STD alpha must be in (0, 1).")


@dataclass(frozen=True)
class ReproducibilityConfig:
    split_seed: int = 24


@dataclass(frozen=True)
class RuntimeConfig:
    cuda_visible_devices: str = "0"


@dataclass(frozen=True)
class Config:
    base: BaseTrainingConfig
    epinet: EpinetTrainingConfig
    ensemble: DeepEnsembleConfig
    mc_dropout: MCDropoutConfig
    benchmark: BenchmarkConfig
    cp_std: CPSTDConfig
    reproducibility: ReproducibilityConfig
    runtime: RuntimeConfig


def get_config() -> Config:
    return Config(
        base=BaseTrainingConfig(),
        epinet=EpinetTrainingConfig(),
        ensemble=DeepEnsembleConfig(),
        mc_dropout=MCDropoutConfig(),
        benchmark=BenchmarkConfig(),
        cp_std=CPSTDConfig(),
        reproducibility=ReproducibilityConfig(),
        runtime=RuntimeConfig(),
    )


RUN = Path(__file__).resolve().parent
DATA_DIR = RUN / "data"
EVALUATION_DATA_DIR = DATA_DIR
OUTPUT_DIR = RUN
NORMALIZATION_NAMES = (
    "stencil_mean", "stencil_std", "cell_mean", "cell_std", "target_std",
    "u_mean", "u_std", "p_mean", "p_std",
)


def config_from_manifest(configuration: dict) -> Config:
    """Restore the settings that produced a checkpoint, independent of defaults."""
    config = get_config()
    return replace(config, **{
        name: replace(getattr(config, name), **values)
        for name, values in configuration.items()
    })


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure_precision(float_precision: str):
    if float_precision != "float32":
        raise ValueError(f"Unsupported float precision: {float_precision}")

    import jax
    import jax.numpy as jnp
    import numpy as np

    jax.config.update("jax_enable_x64", False)
    return np.float32, jnp.float32


def enforce_gpu0_only_environment() -> None:
    configure_cuda(RuntimeConfig.cuda_visible_devices)
    os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"


def get_gpu0_device_description() -> str:
    device = get_gpu0_device()
    platform = getattr(device, "platform", "unknown")
    kind = getattr(device, "device_kind", type(device).__name__)
    device_id = getattr(device, "id", "unknown")
    return f"{platform}:{kind} (id={device_id})"


def verify_runtime() -> str:
    enforce_gpu0_only_environment()
    import jax
    import jax.numpy as jnp

    device = get_gpu0_device_description()
    if jax.config.x64_enabled:
        raise RuntimeError("This example requires float32; JAX x64 must be disabled.")
    jax.config.update("jax_default_matmul_precision", "highest")
    probe = jax.jit(lambda x: jnp.sum(x * x))(jnp.arange(4, dtype=jnp.float32))
    if jax.default_backend() != "gpu" or float(probe) != 14.0 or probe.dtype != jnp.float32:
        raise RuntimeError("GPU 0 runtime verification failed.")
    return device


if __name__ == "__main__":
    print(f"{verify_runtime()}; float32; x64=false; preallocation=false")
