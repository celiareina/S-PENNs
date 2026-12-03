"""Quantities used to compare KdV posterior predictions at fixed times."""

import numpy as np

from spenns.experiments.inverse import relative_l2_error


SNAPSHOT_TIMES = (-1.5, 0.4)


def snapshot_statistics(u_samples, t_test, u_test, snapshot_times=SNAPSHOT_TIMES):
    shape = (np.unique(t_test).size, -1)
    time = np.asarray(t_test).reshape(shape)
    target = np.asarray(u_test).reshape(time.shape)
    values = np.asarray(u_samples).reshape(-1, *time.shape)
    indices = [int(np.argmin(np.abs(time[:, 0] - t))) for t in snapshot_times]
    mean = np.mean(values, axis=0)[indices]
    std = np.std(values, axis=0)[indices]
    errors = np.asarray(
        [relative_l2_error(prediction, truth) for prediction, truth in zip(mean, target[indices])],
        dtype=np.float32,
    )
    return time, target, indices, mean, std, errors


def snapshot_errors(u_samples, t_test, u_test, snapshot_times=SNAPSHOT_TIMES):
    *_, errors = snapshot_statistics(u_samples, t_test, u_test, snapshot_times)
    return np.asarray(snapshot_times, dtype=np.float32), errors
