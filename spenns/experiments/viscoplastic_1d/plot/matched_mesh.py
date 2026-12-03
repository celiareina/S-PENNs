"""Render saved evaluation results on matched bar meshes."""
from __future__ import annotations

import argparse
from pathlib import Path


def render(directory: Path) -> list[Path]:
    from .prediction_fields import _replot_from_uq_results
    from ..evaluation.results import artifact_names
    from ..evaluation.scoring_rules import read_evaluation
    directory = directory.resolve()
    details = directory.parents[3] / "evaluation_details/70_train_traj" / directory.parent.name / directory.name
    evaluation = read_evaluation(details / "evaluation.json")
    _, stem, _, _ = artifact_names(evaluation["method"], evaluation["epistemic_idx_distribution"] or "half_normal")
    return _replot_from_uq_results(uq_results_path=directory / f"{stem}.npz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    render(parser.parse_args().results_dir)


if __name__ == "__main__":
    main()
