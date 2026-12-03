"""Render the additional 1D example from validated saved evaluations."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from spenns.experiments.viscoplastic_1d.evaluation.scoring_rules import (
    DEFAULT_RESULTS_ROOT, discover_uq_results, load_npz,
    summarize_uq_result, validate_comparison,
)
from spenns.experiments.viscoplastic_1d.config import digest
from ..evaluation.results import artifact_names
from .matched_mesh import render
from spenns.experiments.viscoplastic_1d.evaluation.phase_metrics import FIELD_NAMES
from .prediction_fields import plot_combined_rl2e_boxplots


def render_comparison(results_root: Path = DEFAULT_RESULTS_ROOT, *, testing_nodes: int = 30) -> list[Path]:
    paths = discover_uq_results(results_root=results_root, testing_nodes=testing_nodes)
    summaries = [summarize_uq_result(path) for path in paths]
    validate_comparison(summaries)
    directory = results_root / "70_train_traj/figures" / f"{testing_nodes - 1}cells_{testing_nodes}nodes"
    directory.mkdir(parents=True, exist_ok=True)
    outputs, uq_arrays, method_rl2e, distribution_rl2e = [], {}, {}, {}
    for path in paths:
        evaluation = json.loads(path.read_text())
        key = evaluation["method_directory"]
        destination = results_root / "70_train_traj" / key / path.parent.name
        outputs.extend(render(destination))
        distribution = evaluation["epistemic_idx_distribution"] or "half_normal"
        _, stem, _, _ = artifact_names(evaluation["method"], distribution)
        uq_arrays[key] = load_npz(destination / f"{stem}.npz")
        if evaluation["method"] == "spenns":
            distribution_rl2e[distribution] = uq_arrays[key]["full_test_rl2e"]
        else:
            method_rl2e[key] = uq_arrays[key]["full_test_rl2e"]
    boxplot = directory / "viscoplastic1DRL2Eboxplot.png"
    plot_combined_rl2e_boxplots(output_path=boxplot, method_rl2e=method_rl2e,
                               distribution_rl2e=distribution_rl2e, labels=list(FIELD_NAMES))
    outputs.append(boxplot)
    record = dict(methods=list(uq_arrays), dtype="float32", dpi=800,
                  evaluation_manifests=[str(path.resolve()) for path in paths],
                  comparison_identity=summaries[0]["_comparison_identity"],
                  figures={str(path.resolve()): digest(path) for path in outputs})
    (directory / "figures.json").write_text(json.dumps(record, indent=2) + "\n")
    return outputs
