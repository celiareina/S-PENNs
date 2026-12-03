from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from spenns.experiments import configure_cuda, single_cuda_device as get_gpu0_device


EXPERIMENT_DIR = Path(__file__).resolve().parent
DATA_DIR = EXPERIMENT_DIR / "data"
MODELS_DIR = EXPERIMENT_DIR / "models"
RESULTS_DIR = EXPERIMENT_DIR / "results"


@dataclass(frozen=True)
class BaseTrainingConfig:
    seed: int = 24
    num_train_trajectories: int = 140
    hidden_dim: int = 30
    ham_hidden_layers: int = 2
    poisson_hidden_layers: int = 2
    entropy_blocks: int = 2
    learning_rate: float = 3e-3
    epochs: int = 10000
    optimizer: str = "soap"
    integration_scheme: str = "rk4"  # options: forward_euler, rk4, verlet, implicit_midpoint
    float_precision: str = "float32"


@dataclass(frozen=True)
class EpinetTrainingConfig:
    seed: int = 0
    prior_scaler: float = 0.1
    use_zero_init_for_learnable: bool = True
    epinet_epochs: int = 2500
    epinet_lr: float = 3e-3
    optimizer: str = "soap"
    weight_decay: float = 1e-2
    epistemic_idx_dim: int = 5
    epinet_dim: int = 10
    epistemic_idx_distribution: str = "uniform" # options: normal, half-normal, uniform, exponential


@dataclass(frozen=True)
class DeepEnsembleConfig:
    num_members: int = 50
    member_data_fraction: float = 1.0
    member_seed_stride: int = 8888
    member_hidden_dims: tuple[int, ...] = (20, 30, 40)


@dataclass(frozen=True)
class MCDropoutConfig:
    dropout_rate: float = 0.2


@dataclass(frozen=True)
class BenchmarkConfig:
    uq_num_samples: int = 2000
    eval_sample_index: int = 0


@dataclass(frozen=True)
class CPSTDConfig:
    enabled: bool = False
    alpha: float = 0.05
    residual_quantile_lo: float = 0.025
    residual_quantile_hi: float = 0.975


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


def configure_precision(float_precision: str):
    if float_precision != "float32":
        raise ValueError(f"Unsupported float precision: {float_precision}")

    import jax
    import jax.numpy as jnp
    import numpy as np

    jax.config.update("jax_enable_x64", False)
    return np.float32, jnp.float32


def enforce_gpu0_only_environment(physical_gpu: str | None = None) -> None:
    if physical_gpu is None:
        physical_gpu = os.environ.get("SPENNS_GPU", RuntimeConfig.cuda_visible_devices)
    if not physical_gpu.isdecimal():
        raise ValueError("SPENNS_GPU must be a single physical device index")
    configure_cuda(physical_gpu)


def get_gpu0_device_description() -> str:
    device = get_gpu0_device()
    platform = getattr(device, "platform", "unknown")
    kind = getattr(device, "device_kind", type(device).__name__)
    device_id = getattr(device, "id", "unknown")
    return f"{platform}:{kind} (physical={os.environ['CUDA_VISIBLE_DEVICES']}, local={device_id})"


def verify_runtime() -> dict:
    """Verify GPU placement and the float32 precision used by the released motor models."""
    import jax
    import jax.numpy as jnp

    device = get_gpu0_device()
    if jax.config.x64_enabled:
        raise RuntimeError("Chemical motor replay requires JAX_ENABLE_X64=false.")
    probe = jax.jit(lambda x: x @ x.T)(jnp.arange(12, dtype=jnp.float32).reshape(3, 4))
    if probe.dtype != jnp.float32 or float(probe[0, 0]) != 14 or probe.devices() != {device}:
        raise RuntimeError("GPU float32 runtime probe failed.")
    if jax.config.jax_default_matmul_precision is not None:
        raise RuntimeError("Unset JAX_DEFAULT_MATMUL_PRECISION to retain the validated numerical recipe.")
    return {"device": get_gpu0_device_description(), "dtype": "float32", "jax": jax.__version__,
            "jax_enable_x64": False, "jax_default_matmul_precision": None}


if __name__ == "__main__":
    import json

    enforce_gpu0_only_environment()
    print(json.dumps(verify_runtime(), indent=2))
