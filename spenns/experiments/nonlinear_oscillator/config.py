from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from spenns.experiments import configure_cuda, single_cuda_device


ARTIFACT_ROOT = Path(__file__).resolve().parents[3] / "artifacts" / "nonlinear_oscillator"
DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = ARTIFACT_ROOT / "models"
RESULTS_DIR = ARTIFACT_ROOT / "results"


@dataclass(frozen=True)
class ReferenceConfig:
    """Nonlinear oscillator with a hardening quartic potential and unit mass."""

    num: int = 150
    points: int = 1003
    dim: int = 1
    dt: float = 0.015
    k2: float = 1.2
    k4: float = 3.6
    gamma: float = 0.4
    seed: int = 24


@dataclass(frozen=True)
class BaseTrainingConfig:
    seed: int = 24
    num_train_trajectories: int = 60
    hidden_dim: int = 30
    ham_hidden_layers: int = 2
    poisson_hidden_layers: int = 2
    entropy_blocks: int = 2
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    epochs: int = 10000
    optimizer: str = "soap"
    integration_scheme: str = "rk4"  # options: forward_euler, rk4, verlet, implicit_midpoint
    float_precision: str = "float32"


@dataclass(frozen=True)
class EpinetTrainingConfig:
    seed: int = 24
    prior_scaler: float = 0.1
    use_zero_init_for_learnable: bool = True
    epinet_epochs: int = 500
    epinet_lr: float = 3e-3
    optimizer: str = "soap"
    weight_decay: float = 1e-2
    epistemic_idx_dim: int = 5
    epinet_dim: int = 10
    epistemic_idx_distribution: str = "half_normal"
    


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
    enabled: bool = True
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
    reference: ReferenceConfig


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
        reference=ReferenceConfig(),
    )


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


def comparison_environment() -> dict[str, str]:
    """Set the subprocess precision and XLA flags for the method comparison."""
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=RuntimeConfig.cuda_visible_devices,
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_ENABLE_X64="false",
    )
    env.pop("JAX_DEFAULT_MATMUL_PRECISION", None)
    env.setdefault("XLA_FLAGS", "--xla_disable_hlo_passes=multi_output_fusion")
    return env


def get_gpu0_device() -> Any:
    import jax

    if jax.config.x64_enabled:
        raise RuntimeError("Nonlinear oscillator model workflows require JAX_ENABLE_X64=false.")
    return single_cuda_device()


def get_gpu0_device_description() -> str:
    device = get_gpu0_device()
    platform = getattr(device, "platform", "unknown")
    kind = getattr(device, "device_kind", type(device).__name__)
    device_id = getattr(device, "id", "unknown")
    return f"{platform}:{kind} (id={device_id})"


def verify_runtime() -> dict:
    """Execute a float32 operation and verify its placement on the visible GPU."""
    import jax
    import jax.numpy as jnp

    device = get_gpu0_device()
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
