"""Configuration for the inverse benchmark."""

from __future__ import annotations

import os
from pathlib import Path


OUTPUT_DIR = Path.cwd() / "artifacts" / "inverse" / "kdv_epinn"

BASE_HIDDEN_DIMS = (50, 50)
BASE_INPUT_DIM = 2
BASE_OUTPUT_DIM = 1
BASE_FEATURE_DIM = BASE_HIDDEN_DIMS[-1]
EPISTEMIC_IDX_DIM = 5
FIELD_HIDDEN_DIMS = (10, 10)
FIELD_FEATURE_INPUT_DIM = BASE_FEATURE_DIM + BASE_INPUT_DIM
PRIOR_SCALE = 1.0
BASE_LEARNING_RATE = 1e-3
EPINET_LEARNING_RATE = 1e-3
BASE_EPOCHS = 20000
EPINET_EPOCHS = 10000
UQ_SAMPLES = 500
GLOBAL_SEED = int(os.environ.get("SPENNS_GLOBAL_SEED", "42"))
PARAM_HEAD_USE_BIAS = False
PARAM_PRIOR_HEAD_INIT_MODE = "gaussian"
PARAM_LEARN_HEAD_INIT_MODE = "zeros"
OPTIMIZER_NAME = "adamw"
WEIGHT_DECAY = 1e-2

LOSS_WEIGHT_U = 1.0
LOSS_WEIGHT_F = 1.0
TRUE_K_1 = 1.5
TRUE_K_2 = 0.25
HMC_OUTPUT_DIR = Path.cwd() / "artifacts" / "inverse" / "kdv_hmc"
