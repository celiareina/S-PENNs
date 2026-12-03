from __future__ import annotations

import os
import sys
from importlib.util import spec_from_file_location
from pathlib import Path
from typing import Any

from spenns import disable_xla_gpu_preallocation


class _ComparisonEntryPointFinder:
    """Resolve the original comparison module commands to the case runners."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname in (f"{__name__}.nonlinear_oscillator.comparison", f"{__name__}.viscoplastic_2d.comparison"):
            case = fullname.rsplit(".", 2)[1]
            return spec_from_file_location(fullname, Path(__file__).with_name(case) / "run.py")
        return None


sys.meta_path.append(_ComparisonEntryPointFinder())


def configure_cuda(physical_gpu: str) -> None:
    """Select the experiment's GPU and float32 backend before JAX starts."""
    disable_xla_gpu_preallocation()
    os.environ["JAX_ENABLE_X64"] = "false"
    os.environ["CUDA_VISIBLE_DEVICES"] = physical_gpu
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["JAX_PLATFORM_NAME"] = "cuda"


def single_cuda_device() -> Any:
    import jax

    try:
        devices = jax.devices("cuda")
    except Exception as exc:
        raise RuntimeError("Could not initialize the JAX CUDA backend.") from exc
    if len(devices) != 1 or getattr(devices[0], "id", None) not in (0, None):
        raise RuntimeError(f"Expected one visible CUDA device with logical id 0, found {devices!r}.")
    return devices[0]


def should_update_progress_postfix(epoch: int, total_epochs: int, interval: int = 100) -> bool:
    epoch = int(epoch)
    total_epochs = int(total_epochs)
    interval = int(interval)

    if total_epochs < 1:
        raise ValueError(f"total_epochs must be >= 1. Got {total_epochs}.")
    if interval < 1:
        raise ValueError(f"interval must be >= 1. Got {interval}.")
    if epoch < 0 or epoch >= total_epochs:
        raise ValueError(
            f"epoch must be in [0, total_epochs). Got epoch={epoch}, total_epochs={total_epochs}."
        )

    return epoch == 0 or (epoch + 1) % interval == 0 or epoch == total_epochs - 1


def experiment_sources(directory: Path) -> dict[str, Path]:
    """Collect the experiment's Python packages and shared source dependencies."""
    sources = {}
    pending = [directory]
    while pending:
        package = pending.pop()
        for path in package.glob("*.py"):
            sources[str(path.relative_to(directory))] = path
        pending.extend(init.parent for init in package.glob("*/__init__.py"))
    spenns = Path(__file__).resolve().parent.parent
    shared = ("__init__.py", "experiments/__init__.py", "run_uq.py", "numerics/__init__.py", "numerics/soap.py",
              "plot/style.py", "plot/result_files.py", "plot/prediction_diagnostics.py",
              "uq/__init__.py", "uq/artifacts.py", "uq/cp_std.py", "uq/scoring.py")
    if directory.name in ("chemical_motor", "nonlinear_oscillator", "viscoplastic_1d"):
        shared += ("numerics/random_seeds.py", "uq/checkpoints.py", "uq/splitting.py")
    if directory.name in ("chemical_motor", "nonlinear_oscillator"):
        shared += ("numerics/ode.py", "uq/trajectory_scores.py")
    for name in shared:
        sources[f"spenns/{name}"] = spenns / name
    return dict(sorted(sources.items()))
