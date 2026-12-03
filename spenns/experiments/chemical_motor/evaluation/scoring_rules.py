#!/usr/bin/env python3
"""Score saved probabilistic predictions for the chemical motor."""

from __future__ import annotations

from functools import partial

import numpy as np

from spenns.uq import scoring
from spenns.uq.scoring import (
    RESULT_GLOB as RESULT_GLOB,
    default_output_csv_path as default_output_csv_path,
    format_summary_table as format_summary_table,
    save_summary_csv as save_summary_csv,
)

from ..config import RESULTS_DIR as DEFAULT_RESULTS_ROOT


PAPER_EPINET_DISTRIBUTIONS = ("half_normal",)

_SCORE_OPTIONS = dict(dtype=np.float64, require_finite=False)

discover_uq_results = partial(scoring.discover_uq_results, epinet_distributions=PAPER_EPINET_DISTRIBUTIONS)
compute_component_crps = partial(scoring.compute_component_crps, **_SCORE_OPTIONS)
compute_energy_score = partial(scoring.compute_ode_energy_score, **_SCORE_OPTIONS)
summarize_uq_result = partial(scoring.summarize_uq_result, **_SCORE_OPTIONS)


def main() -> int:
    return scoring.main(experiment="chemical_motor")


if __name__ == "__main__":
    raise SystemExit(main())
