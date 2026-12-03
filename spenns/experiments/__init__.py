from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from spenns import disable_xla_gpu_preallocation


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


def experiment_sources(directory: Path) -> dict[str, Path]:
    """Collect the experiment's Python packages and the shared runtime and plotting sources."""
    sources = {}
    pending = [directory]
    while pending:
        package = pending.pop()
        for path in package.glob("*.py"):
            sources[str(path.relative_to(directory))] = path
        pending.extend(init.parent for init in package.glob("*/__init__.py"))
    spenns = Path(__file__).resolve().parent.parent
    shared = ("__init__.py", "experiments/__init__.py", "run_uq.py",
              "plot/style.py", "plot/result_files.py", "plot/prediction_diagnostics.py")
    for name in shared:
        sources[f"spenns/{name}"] = spenns / name
    if directory.name in ("chemical_motor", "nonlinear_oscillator", "viscoplastic_1d"):
        sources["spenns/uq/splitting.py"] = spenns / "uq/splitting.py"
    return dict(sorted(sources.items()))
