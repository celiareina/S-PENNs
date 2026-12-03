"""Update conformal intervals from saved scores and moments without inference."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config import INTERVAL_ALPHA, verify_runtime
import numpy as np
from .checkpoint import absolute_statistics, centered_statistics, conformal_quantile, validate_results
from ..data.fem import Mesh
from spenns.uq.artifacts import checksum, write_json
from .rollout import field_masks


def recalibrate_results(directory: Path, alpha: float) -> dict:
    if alpha != INTERVAL_ALPHA:
        raise ValueError("The 2D example requires 95% intervals: alpha must be 0.05")
    directory = Path(directory).resolve()
    record = validate_results(directory)
    if record["method"] != "epinet" or not record["calibration_enabled"]:
        raise ValueError("Recalibration requires completed coarse-mesh S-PENNs calibration")
    if record.get("uncalibrated_alpha", record["alpha"]) != INTERVAL_ALPHA:
        raise ValueError("Saved raw intervals are not 95%; run replay_intervals before recalibration")
    source = Path(record["source"])/"manifest.json"
    if checksum(source) != record["source_sha256"]:
        raise ValueError("Evaluation reference manifest changed")
    with np.load(directory/record["geometry"]["file"], allow_pickle=False) as saved:
        mesh = Mesh(**{name: saved[name] for name in Mesh.__dataclass_fields__})
    active, groups = field_masks(mesh)
    with np.load(directory/"calibration.npz", allow_pickle=False) as saved:
        calibration = dict(saved)
    np.testing.assert_array_equal(calibration["active"], active)
    # These entries are placeholders, not calibration targets or observations.
    calibration["scores"][:, 0] = 0
    calibration["scores"][:, :, ~active] = 0
    qhat = conformal_quantile(calibration["scores"], alpha)
    calibration.update(qhat=qhat, alpha=np.float32(alpha))
    provenance = dict(
        updated_utc=datetime.now(timezone.utc).isoformat(),
        previous_alpha=record["alpha"], alpha=alpha,
        input_manifest_sha256=checksum(directory/"manifest.json"),
        input_calibration_sha256=record["calibration_sha256"],
        source_sha256=checksum(Path(__file__)), predictions_recomputed=False,
        excluded_score_coordinates=["all initial values", "prescribed boundary displacement and momentum"],
        input_test_sha256={case["file"]: case["sha256"] for case in record["cases"] if case["split"] == "test"},
    )
    # Raw empirical quantiles retain the level used during the original rollouts.
    record.setdefault("uncalibrated_alpha", record["alpha"])
    record.update(alpha=alpha, recalibration=provenance)
    with TemporaryDirectory(prefix=".recalibrate-", dir=directory) as temporary:
        staged = Path(temporary)
        geometry = record["geometry"]["file"]
        (staged/geometry).hardlink_to(directory/geometry)
        replacements = ["calibration.npz"]
        np.savez_compressed(staged/"calibration.npz", **calibration)
        record["calibration_sha256"] = checksum(staged/"calibration.npz")
        for case in record["cases"]:
            filename = case["file"]
            if case["split"] == "calibration":
                (staged/filename).hardlink_to(directory/filename)
                continue
            with np.load(directory/filename, allow_pickle=False) as saved:
                arrays = dict(saved)
            floor = arrays["std_floor"]
            if floor.dtype != np.float32 or not np.isfinite(floor).all() or np.any(floor <= 0):
                raise ValueError("Saved standard-deviation floor must be positive finite float32")
            radius = qhat*np.maximum(arrays["std"], floor)
            centered = centered_statistics(arrays, groups[-1])
            lower, upper = centered["mean"]-radius, centered["mean"]+radius
            arrays.update(absolute_statistics(dict(lower_calibrated=lower, upper_calibrated=upper),
                                              groups[-1], float(arrays["temperature_origin"])))
            covered = (centered["reference"] >= lower) & (centered["reference"] <= upper)
            case["coverage"] = [float(np.mean(covered[1:, group], dtype=np.float32)) for group in groups]
            np.savez_compressed(staged/filename, **arrays)
            case["sha256"] = checksum(staged/filename)
            replacements.append(filename)
        validate_results(staged, record=record)
        write_json(staged/"manifest.json", record)
        if checksum(directory/"manifest.json") != provenance["input_manifest_sha256"]:
            raise ValueError("Evaluation manifest changed during recalibration")
        for filename in replacements:
            (staged/filename).replace(directory/filename)
        (staged/"manifest.json").replace(directory/"manifest.json")
    return validate_results(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--alpha", type=float, default=INTERVAL_ALPHA)
    args = parser.parse_args()
    verify_runtime()
    for directory in args.directories:
        record = recalibrate_results(directory, args.alpha)
        print(f"{directory}: complete; calibrated coverage {1-record['alpha']:.0%}; saved predictions reused")


if __name__ == "__main__":
    main()
