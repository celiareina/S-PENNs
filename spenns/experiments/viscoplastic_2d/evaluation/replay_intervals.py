"""Replay a completed evaluation at 95% using its frozen model and reference data."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from ..config import DEFAULT_SAMPLE_BATCH_SIZE, INTERVAL_ALPHA, reference_config, verify_runtime
import numpy as np
from .checkpoint import evaluate_uq, scoring_statistics, temperature_increment_statistics, validate_results, verify_scoring
from ..data.fem import Mesh
from spenns.uq.artifacts import checksum, write_json
from .rollout import accuracy_metrics, field_masks


def verify_intervals(directory: Path) -> dict:
    """Check the full saved result and independently audit its raw 95% coverage."""
    record = validate_results(directory)
    if record["alpha"] != INTERVAL_ALPHA or record["uncalibrated_alpha"] != INTERVAL_ALPHA:
        raise ValueError("Both raw and calibrated intervals must use alpha=0.05")
    with np.load(directory/record["geometry"]["file"], allow_pickle=False) as saved:
        mesh = Mesh(**{name: saved[name] for name in Mesh.__dataclass_fields__})
    active, groups = field_masks(mesh)
    temperature = reference_config(record["reference_config"]).material.reference_temperature
    calibration_scores, qhat = None, None
    if record["calibration_enabled"]:
        with np.load(directory/"calibration.npz", allow_pickle=False) as saved:
            calibration_scores, qhat = saved["scores"], saved["qhat"]
            np.testing.assert_array_equal(saved["active"], active)
        np.testing.assert_array_equal(calibration_scores[:, 0], 0)
        np.testing.assert_array_equal(calibration_scores[:, :, ~active], 0)
        rank = int(np.ceil((len(calibration_scores)+1)*.95))
        expected = np.sort(calibration_scores, axis=0)[rank-1]
        np.testing.assert_array_equal(qhat, expected)
    for case in record["cases"]:
        with np.load(directory/case["file"], allow_pickle=False) as saved:
            centered = scoring_statistics(saved, groups[-1], record)
            metrics = accuracy_metrics(centered["mean"], centered["reference"], groups, temperature,
                                       temperature_increment=temperature_increment_statistics(record))
            for name, value in metrics.items():
                np.testing.assert_allclose(case[name], value, rtol=2e-6, atol=0)
            covered = (centered["reference"] >= centered["lower"]) & (centered["reference"] <= centered["upper"])
            coverage = [np.mean(covered[1:, group], dtype=np.float32) for group in groups]
            width = centered["upper"]-centered["lower"]
            widths = [np.mean(width[1:, group], dtype=np.float32) for group in groups]
            np.testing.assert_allclose(saved["raw_coverage_by_level"][-1], coverage, rtol=0, atol=1e-6)
            np.testing.assert_allclose(saved["raw_mean_width_by_level"][-1], widths, rtol=2e-5, atol=1e-10)
            if case["split"] == "calibration":
                position = record["expected_calibration"].index(case["index"])
                expected = np.zeros_like(centered["reference"])
                expected[1:, active] = (np.abs(centered["reference"][1:, active]-centered["mean"][1:, active])
                                       /np.maximum(saved["std"][1:, active], saved["std_floor"][active]))
                np.testing.assert_array_equal(calibration_scores[position], expected)
            elif qhat is not None:
                radius = qhat*np.maximum(saved["std"], saved["std_floor"])
                np.testing.assert_array_equal(centered["lower_calibrated"], centered["mean"]-radius)
                np.testing.assert_array_equal(centered["upper_calibrated"], centered["mean"]+radius)
                covered = ((centered["reference"] >= centered["lower_calibrated"])
                           & (centered["reference"] <= centered["upper_calibrated"]))
                coverage = [np.mean(covered[1:, group], dtype=np.float32) for group in groups]
            np.testing.assert_allclose(case["coverage"], coverage, rtol=0, atol=1e-6)
    return record


def replay_evaluation(directory: Path, output: Path, *, sample_batch_size: int = DEFAULT_SAMPLE_BATCH_SIZE,
                      chunk_frames: int = 10, resume: bool = False) -> dict:
    verify_runtime()
    directory, output = Path(directory).resolve(), Path(output).resolve()
    before = validate_results(directory, for_replay=True)
    input_hash = checksum(directory/"manifest.json")
    record = evaluate_uq(Path(before["model"]), Path(before["source"]), output,
                         calibrate=before["calibration_enabled"], dt=before["dt"],
                         samples=before["samples"], alpha=INTERVAL_ALPHA,
                         sample_batch_size=sample_batch_size, chunk_frames=chunk_frames, resume=resume)
    verify_scoring(record)
    for name in ("model", "checkpoint_sha256", "source", "source_sha256", "samples", "dt",
                 "expected_calibration", "expected_test", "calibration_enabled"):
        if before[name] != record[name]:
            raise ValueError(f"Replay changed evaluation identity: {name}")
    if checksum(directory/"manifest.json") != input_hash:
        raise ValueError("Original evaluation changed during replay")
    record["interval_replay"] = dict(
        completed_utc=datetime.now(timezone.utc).isoformat(),
        previous_manifest_sha256=input_hash,
        previous_alpha=before["alpha"],
        previous_uncalibrated_alpha=before.get("uncalibrated_alpha", before["alpha"]),
        previous_score_estimator=before["score_estimator"],
        predictions_recomputed=True, training_performed=False,
        source_sha256=checksum(Path(__file__)),
    )
    write_json(output/"manifest.json", record)
    return verify_intervals(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample-batch-size", type=int, default=DEFAULT_SAMPLE_BATCH_SIZE)
    parser.add_argument("--chunk-frames", type=int, default=10)
    parser.add_argument("--resume", action="store_true", help="Reuse verified cases from an interrupted replay.")
    args = parser.parse_args()
    replay_evaluation(args.directory, args.output,
                      sample_batch_size=args.sample_batch_size, chunk_frames=args.chunk_frames, resume=args.resume)


if __name__ == "__main__":
    main()
