from __future__ import annotations

import os


def disable_xla_gpu_preallocation() -> None:
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


disable_xla_gpu_preallocation()

__version__ = "0.1.0"
__all__ = ["__version__"]
