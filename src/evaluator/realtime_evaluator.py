"""Reproduce V2 tracking metrics, GPS plots and the V1 bias diagnostic."""
from pathlib import Path
import json

import numpy as np
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation

from src.algorithm.advanced_factor_graph import imu_dead_reckoning_3d
from src.algorithm.realtime_factor_graph_v2 import simulate_closed_loop_drone_stream


def check_imu(case):
    def read(name):
        return np.loadtxt(Path("data/advanced") / case / name, delimiter=",", skiprows=1)

    gt, imu = read("ground_truth.csv"), read("imu.csv")
    np.testing.assert_allclose(gt[:, 0], imu[:, 0])
    r = Rotation.from_euler("ZYX", gt[0, 9:6:-1]).as_rotvec()
    init = np.r_[gt[0, 1:7], r, np.zeros(6)]
    result = {}
    # Offline diagnostic only. Never feed true bias into the estimator.
    for name, bias in [("raw", 0), ("oracle_bias", gt[:, 10:16])]:
        m = imu[:, 1:7] - bias
        dr = imu_dead_reckoning_3d(imu[:, 0], m[:, :3], m[:, 3:], init)
        error = np.linalg.norm(dr[:, :3] - gt[:, 1:4], axis=1)
        result[name] = dict(rmse_m=float(np.sqrt(np.mean(error**2))), final_m=float(error[-1]))
    return result


def evaluate(out, preset, seed, window):
    chunks = simulate_closed_loop_drone_stream(
        preset_name=preset, seed=seed, window_size=window, output_dir=out
    )
    points = []
    for event in chunks:
        if event["type"] == "chunk":
            points.extend(zip(*(event["gps"][axis] for axis in "xyz")))
    assert event["type"] == "done"
    metrics = event["metrics"]
    if out:
        gps = np.loadtxt(out / "v2_gps.csv", delimiter=",", skiprows=1)
        flight = np.loadtxt(out / "v2_closed_loop.csv", delimiter=",", skiprows=1)
        np.testing.assert_allclose(points, gps[:, 1:], atol=0.00051)
        times = np.arange(0, 25.5, 0.5)
        np.testing.assert_array_equal(gps[:, 0], times[(times < 8) | (times > 13)])
        imu_error = np.linalg.norm(flight[:, 4:7] - flight[:, 1:4], axis=1)
        np.testing.assert_allclose(np.sqrt(np.mean(imu_error**2)), metrics["tracking_rmse_no_fg_m"])
        np.testing.assert_allclose(imu_error.max(), metrics["tracking_max_no_fg_m"])
        error = np.linalg.norm(flight[:, 7:10] - flight[:, 1:4], axis=1)
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), metrics["tracking_rmse_fg_v2_m"])
        fig = Figure(figsize=(12, 5), layout="constrained")
        xy, err = fig.subplots(1, 2)
        for i, color, label in [(1, "black", "Reference"), (4, "#ce4242", "IMU only"),
                                (7, "#008463", "FG v2")]:
            style = "--" if i == 4 else "-"
            xy.plot(flight[:, i], flight[:, i+1], color=color, linestyle=style, label=label)
            if i != 1:
                e = np.linalg.norm(flight[:, i:i+3] - flight[:, 1:4], axis=1)
                err.plot(flight[:, 0], e, color=color, linestyle=style, label=label)
        xy.scatter(gps[:, 1], gps[:, 2], color="#2563eb", s=22, label="GPS antenna", zorder=4)
        xy.set(xlabel="East (m)", ylabel="North (m)", aspect="equal", title="Spiral / seed 42")
        err.axvspan(8, 13, color="grey", alpha=.18, label="GPS outage")
        err.set(xlabel="Time (s)", ylabel="3D tracking error (m)", title="Closed-loop flight")
        for ax in (xy, err):
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.savefig(out / "tracking.png", dpi=150)
    return dict(preset=preset, seed=seed, window=window, **metrics)


if __name__ == "__main__":
    folder = Path("artifacts/v2_eval")
    runs = [evaluate(folder, "spiral_3d", 42, 12)]
    runs.append(evaluate(None, "spiral_3d", 42, 16))
    for preset in ("spiral_3d", "figure8_3d"):
        for seed in (7, 23, 42):
            if (preset, seed) != ("spiral_3d", 42):
                runs.append(evaluate(None, preset, seed, 12))
    report = dict(runs=runs, imu={k: check_imu(k) for k in ("nominal_3d", "full_challenge")})
    (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    for run in runs:
        print(run["preset"], run["seed"], run["window"],
              *(round(run[k], 3) for k in ("tracking_rmse_no_fg_m", "tracking_rmse_fg_v2_m",
                                          "tracking_max_fg_v2_m", "mean_solve_time_ms")))
