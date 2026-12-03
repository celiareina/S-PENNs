"""One-dimensional Perzyna viscoplastic bar with two prediction meshes."""

import os

# Set before any of this package's model modules can import JAX.
os.environ["JAX_ENABLE_X64"] = "false"
