"""Export and plot completed float32 evaluations using saved statistics only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spenns.experiments.viscoplastic_1d.evaluation.calibration import ALPHA_LEVELS, STD_FLOOR, coverage_curve
from spenns.experiments.viscoplastic_1d.config import digest
from spenns.experiments.viscoplastic_1d.evaluation.scoring_rules import load_npz, read_evaluation
from spenns.experiments.viscoplastic_1d.evaluation.phase_metrics import FIELD_NAMES
from spenns.experiments.viscoplastic_1d.float32_arrays import save_npz
from spenns.uq.scoring import field_slices


PREDICTION_FILENAMES = {
    "spenns_half_normal": "viscoplastic1DHalfNormal.png", "spenns_uniform": "viscoplastic1DUniform.png",
    "spenns_exponential": "viscoplastic1DExponential.png", "deep_ensemble": "viscoplastic1DEnsembles.png",
    "mc_dropout": "viscoplastic1DDropout.png",
}


def validate_interval_coverage(case: dict, scores: np.ndarray, qhat: np.ndarray,
                               mask: np.ndarray, slices: dict) -> tuple[np.ndarray, int]:
    reference = case["reference"]
    lower, upper = case["lower_calibrated"], case["upper_calibrated"]
    radius = qhat * np.maximum(case["std"], STD_FLOOR)
    if (not np.array_equal(lower, case["mean"] - radius)
            or not np.array_equal(upper, case["mean"] + radius)):
        raise ValueError("Saved calibrated bounds differ from the mean and calibrated radius.")
    within = (reference >= lower) & (reference <= upper)
    different = within != (scores <= qhat)
    different[0] = False
    different[:, ~mask] = False
    # Float32 division and interval construction can disagree at a threshold,
    # including cancellation near zero. Audit the count without changing hits.
    coverage = np.array([within[1:, columns][:, mask[columns]].mean(dtype=np.float32)
                         for columns in slices.values()], dtype=np.float32)
    return coverage, int(different.sum())


def artifact_names(method: str, distribution: str) -> tuple[str, str, str, str]:
    if method == "spenns":
        tag = f"spenns_ntrain70_{distribution}"
        return tag, f"spenns_uq_ntrain70_{distribution}", f"spenns_cp_ntrain70_{distribution}", f"spenns_pred_ntrain70_{distribution}"
    if method == "deep_ensemble":
        tag = "deep_ensemble_ntrain70"
        return tag, f"ensemble_uq_results_{tag}", f"ensemble_cp_std_{tag}", f"ensemble_uq_predictions_{tag}"
    if method == "mc_dropout":
        return "mc_dropout_ntrain70", "mc_dropout_uq_results_ntrain70", "mc_dropout_cp_std_ntrain70", "mc_dropout_uq_predictions_ntrain70"
    raise ValueError(f"Unsupported paper method: {method}")


def export_results(directory: Path) -> Path:
    directory = directory.resolve()
    root, key = directory.parents[3], directory.parent.name
    details = root / "evaluation_details/70_train_traj" / key / directory.name
    evaluation = read_evaluation(details / "evaluation.json")
    cells = evaluation["testing_nodes"] - 1
    slices = field_slices(n_nodes=cells + 1, n_cells=cells)
    indices = evaluation["test_indices"]
    phases = load_npz(details / "phase_metrics.npz")
    summaries = [load_npz(details / f"paper_statistics_{index}.npz") for index in indices]
    representative = load_npz(details / f"test_{indices[0]}.npz")
    hits = np.sum([row["coverage_hits"] for row in summaries], axis=0)
    totals = np.sum([row["coverage_totals"] for row in summaries], axis=0)
    uncalibrated_coverage = hits.astype(np.float32) / totals.astype(np.float32)
    directory.mkdir(parents=True, exist_ok=True)
    distribution = evaluation["epistemic_idx_distribution"] or "half_normal"
    tag, uq_stem, cp_stem, _ = artifact_names(evaluation["method"], distribution)
    extra = {}
    if evaluation["calibrated"]:
        calibration = load_npz(details / "calibration.npz")
        mask, qhat = calibration["include_mask"], calibration["qhat"]
        calibration_scores = np.load(details / "calibration_scores.npy", mmap_mode="r")
        test_scores, ties = [], 0
        for position, index in enumerate(indices):
            case = load_npz(details / f"test_{index}.npz")
            scores = np.abs(case["reference"] - case["mean"]) / np.maximum(case["std"], STD_FLOOR)
            coverage, rounded = validate_interval_coverage(case, scores, qhat, mask, slices)
            np.testing.assert_allclose(coverage, phases["calibrated_coverage"][position, 0], rtol=2e-6, atol=2e-7)
            test_scores.append(scores)
            ties += rounded
        test_scores = np.stack(test_scores)
        extra.update(coverage_empirical_calibrated_marginal=coverage_curve(calibration_scores, test_scores, mask, slices),
                     calibrated_uncertainty=qhat * np.maximum(representative["std"], STD_FLOOR),
                     cp_std_alpha=evaluation["alpha"],
                     cp_std_artifact_path=str(directory / f"{cp_stem}.npz"))
        save_npz(directory / f"{cp_stem}.npz", qhat_marginal=qhat, alpha=evaluation["alpha"],
                 include_mask=mask, calibration_global_indices=evaluation["calibration_indices"],
                 physical_interval_endpoint_rounding_ties=ties,
                 state_lower_marginal=representative["lower_calibrated"],
                 state_upper_marginal=representative["upper_calibrated"])
    crps = np.mean(np.stack([s["field_crps"] for s in summaries]), axis=0, dtype=np.float32)
    energy_score = np.mean(np.asarray([s["energy_score"] for s in summaries], dtype=np.float32))
    uq_path = directory / f"{uq_stem}.npz"
    save_npz(uq_path, method=evaluation["method"], epistemic_idx_distribution=distribution,
             pred_mean=representative["mean"], pred_std=representative["std"],
             pred_q025=representative["lower"], pred_q975=representative["upper"],
             pred_ci_method="empirical_quantile_0.025_0.975", reference_states=representative["reference"],
             time_set=representative["time"], rl2e=phases["rl2e"][0, 0], full_test_rl2e=phases["rl2e"][:, 0],
             sample_index=0, global_test_index=indices[0], confidence_alpha=0.05,
             coverage_alpha_levels=ALPHA_LEVELS, coverage_target=1 - ALPHA_LEVELS,
             coverage_empirical_uncalibrated=uncalibrated_coverage, n_nodes=cells + 1, n_cells=cells, field_labels=FIELD_NAMES,
             length=evaluation["training_protocol"]["reference_protocol"]["length"],
             mean_es_full_traj=energy_score, scoring_trajectory_count=len(indices),
             num_samples=int(summaries[0]["num_samples"]),
             attempted_samples_per_trajectory=evaluation["samples_per_trajectory"],
             finite_test_sample_counts=[int(row["num_samples"]) for row in summaries],
             num_realizations_discarded=evaluation["num_realizations_discarded"],
             train_idx=evaluation["train_indices"],
             val_idx=evaluation["calibration_indices"], test_idx=indices, test_global_indices=indices,
             dataset_sha256=evaluation["testing_dataset_sha256"],
             checkpoint_sha256=json.dumps(evaluation["checkpoint_sha256"], sort_keys=True),
             evaluation_manifest=str(details / "evaluation.json"),
             plot_prediction_path=str(directory / PREDICTION_FILENAMES[key]),
             **{f"mean_field_crps_{name}": value for name, value in zip(FIELD_NAMES, crps)}, **extra)
    save_npz(directory / "phase_metrics.npz", **phases)
    save_npz(directory / f"metrics_{tag}.npz", method=evaluation["method"],
             full_test_rl2e=phases["rl2e"][:, 0], train_elapsed_sec=evaluation["training_seconds"],
             inference_elapsed_sec=np.sum(np.asarray([s["rollout_elapsed_sec"] for s in summaries], dtype=np.float32)),
             statistics_elapsed_sec=np.sum(np.asarray([s["statistics_elapsed_sec"] for s in summaries], dtype=np.float32)),
             samples_per_trajectory=evaluation["samples_per_trajectory"])
    record = dict(status="complete", method_directory=key, dtype="float32", raw_samples_retained=False,
                  source=str(details / "evaluation.json"), checkpoint_sha256=evaluation["checkpoint_sha256"],
                  scoring_definition="Raw empirical CRPS and full-trajectory all-pairs energy score; initial and prescribed coordinates excluded.",
                  artifacts={p.name: digest(p) for p in directory.glob("*.npz")})
    (details / "paper_results.json").write_text(json.dumps(record, indent=2) + "\n")
    return uq_path


def render(directory: Path) -> list[Path]:
    from .prediction_fields import _replot_from_uq_results
    return _replot_from_uq_results(uq_results_path=export_results(directory))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    render(parser.parse_args().results_dir)


if __name__ == "__main__":
    main()
