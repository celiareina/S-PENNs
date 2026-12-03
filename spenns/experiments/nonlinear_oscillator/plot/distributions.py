#!/usr/bin/env python3
"""Standalone script that generates nonlinearOscillatorDistributionCompare.png."""

from __future__ import annotations

from pathlib import Path

from spenns.plot.prediction_diagnostics import (
    distribution_main,
    replot_distribution_comparison_collection as _replot_distributions,
)

from ..config import RESULTS_DIR as DEFAULT_RESULTS_DIR


DISTRIBUTION_OUTPUT_FILENAME = "nonlinearOscillatorDistributionCompare.png"


def replot_distribution_comparison_collection(*, uq_paths: list[Path]) -> list[tuple[str, list[Path]]]:
    return _replot_distributions(uq_paths=uq_paths, output_filename=DISTRIBUTION_OUTPUT_FILENAME)


def main() -> None:
    distribution_main(default_results_dir=DEFAULT_RESULTS_DIR, output_filename=DISTRIBUTION_OUTPUT_FILENAME)


if __name__ == "__main__":
    main()
