"""Simple local web server to run v1 3D Factor-Graph INS/GPS interactively."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from src.algorithm.advanced_factor_graph import imu_dead_reckoning_3d, run_advanced_fusion
from src.algorithm.realtime_factor_graph_v2 import (
    simulate_closed_loop_drone,
    simulate_closed_loop_drone_stream,
)
from src.data_generator.advanced_generator import generate_advanced_dataset
from src.evaluator.advanced_evaluator import evaluate_advanced

WEB_DIR = Path(__file__).resolve().parent
WORK_DIR = Path("artifacts/web_run")


def _xyz_dict(arr: np.ndarray, stride: int = 1) -> dict[str, list[float]]:
    sub = arr[::stride]
    return {
        "x": sub[:, 0].round(3).tolist(),
        "y": sub[:, 1].round(3).tolist(),
        "z": sub[:, 2].round(3).tolist(),
    }


def execute_pipeline(params: dict[str, Any]) -> dict[str, Any]:
    """Generate 3D dataset, run Factor Graph v1, and return trajectories + metrics."""
    t0 = time.perf_counter()
    cfg = {
        "scenario_name": "web_run",
        "mode": params.get("mode", "preset"),
        "preset_name": params.get("preset_name", "spiral_3d"),
        "x_expr": params.get("x_expr", "25*cos(0.2*t)"),
        "y_expr": params.get("y_expr", "25*sin(0.2*t)"),
        "z_expr": params.get("z_expr", "10 + 0.3*t"),
        "duration_s": float(params.get("duration_s", 25.0)),
        "imu_hz": 100.0,
        "gps_hz": 2.0,
        "seed": int(params.get("seed", 42)),
        "gps_outages": params.get("gps_outages", []),
        "gps_outlier_prob": float(params.get("gps_outlier_prob", 0.0)),
        "gps_outlier_std": 18.0,
    }

    dataset_dir = generate_advanced_dataset(cfg, output_dir=WORK_DIR / "dataset")
    est_csv = WORK_DIR / "est.csv"
    run_advanced_fusion(dataset_dir, output_csv=est_csv, keyframe_hz=5.0)
    metrics, _ = evaluate_advanced(dataset_dir, est_csv)

    imu = np.loadtxt(dataset_dir / "imu.csv", delimiter=",", skiprows=1)
    gps = np.loadtxt(dataset_dir / "gps.csv", delimiter=",", skiprows=1)
    gt = np.loadtxt(dataset_dir / "ground_truth.csv", delimiter=",", skiprows=1)
    est = np.loadtxt(est_csv, delimiter=",", skiprows=1)

    r0 = Rotation.from_euler("ZYX", [gt[0, 9], gt[0, 8], gt[0, 7]], degrees=False).as_rotvec()
    init_state = np.concatenate([gt[0, 1:4], gt[0, 4:7], r0, np.zeros(6)])
    dr_xyz = imu_dead_reckoning_3d(imu[:, 0], imu[:, 1:4], imu[:, 4:7], init_state)[:, 0:3]

    return {
        "elapsed_s": time.perf_counter() - t0,
        "metrics": metrics,
        "gt_xyz": _xyz_dict(gt[:, 1:4], stride=5),
        "dr_xyz": _xyz_dict(dr_xyz, stride=5),
        "gps_xyz": _xyz_dict(gps[:, 1:4], stride=1),
        "est_xyz": _xyz_dict(est[:, 1:4], stride=5),
    }


def execute_v2_realtime(params: dict[str, Any]) -> dict[str, Any]:
    """Run v2 real-time sliding-window Factor Graph closed-loop drone stabilization."""
    t0 = time.perf_counter()
    res = simulate_closed_loop_drone(
        mode=str(params.get("mode", "preset")),
        preset_name=str(params.get("preset_name", "spiral_3d")),
        x_expr=str(params.get("x_expr", "25*cos(0.2*t)")),
        y_expr=str(params.get("y_expr", "25*sin(0.2*t)")),
        z_expr=str(params.get("z_expr", "10 + 0.3*t")),
        duration_s=float(params.get("duration_s", 25.0)),
        seed=int(params.get("seed", 42)),
        gps_outages=params.get("gps_outages", [[8.0, 13.0]]),
        gps_outlier_prob=float(params.get("gps_outlier_prob", 0.06)),
        window_size=int(params.get("window_size", 12)),
        output_dir=WORK_DIR / "v2_demo",
    )
    return {
        "version": "v2",
        "elapsed_s": time.perf_counter() - t0,
        "metrics": res["metrics"],
        "ref_xyz": _xyz_dict(res["p_ref"], stride=5),
        "nofg_xyz": _xyz_dict(res["p_no_fg"], stride=5),
        "fgv2_xyz": _xyz_dict(res["p_fg_v2"], stride=5),
        "gps_xyz": _xyz_dict(res["p_gps"], stride=1) if "p_gps" in res else {"x": [], "y": [], "z": []},
    }


class FactorGraphHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = (WEB_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self.send_error(404)

    def _handle_v2_stream(self, params: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        speed = float(params.get("playback_speed", 1.0))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        try:
            stream = simulate_closed_loop_drone_stream(
                mode=str(params.get("mode", "preset")),
                preset_name=str(params.get("preset_name", "spiral_3d")),
                x_expr=str(params.get("x_expr", "25*cos(0.2*t)")),
                y_expr=str(params.get("y_expr", "25*sin(0.2*t)")),
                z_expr=str(params.get("z_expr", "10 + 0.3*t")),
                duration_s=float(params.get("duration_s", 25.0)),
                seed=int(params.get("seed", 42)),
                gps_outages=params.get("gps_outages", [[8.0, 13.0]]),
                gps_outlier_prob=float(params.get("gps_outlier_prob", 0.06)),
                window_size=int(params.get("window_size", 12)),
                emit_stride=5,
                output_dir=WORK_DIR / "v2_demo",
            )
            for event in stream:
                if speed > 0 and event.get("type") == "chunk":
                    sim_t = float(event["metrics"]["t_now"])
                    target_wall = sim_t / speed
                    elapsed = time.perf_counter() - t0
                    if target_wall > elapsed:
                        time.sleep(target_wall - elapsed)
                if event.get("type") == "done":
                    event["elapsed_s"] = time.perf_counter() - t0
                line = (json.dumps(event) + "\n").encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            try:
                err_line = (json.dumps({"type": "error", "error": str(exc)}) + "\n").encode("utf-8")
                self.wfile.write(err_line)
                self.wfile.flush()
            except OSError:
                pass

    def do_POST(self) -> None:
        if self.path == "/api/run_v2_stream":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                params = json.loads(self.rfile.read(length).decode("utf-8"))
                self._handle_v2_stream(params)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if self.path != "/api/run":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            params = json.loads(self.rfile.read(length).decode("utf-8"))
            if params.get("version") == "v2":
                result = execute_v2_realtime(params)
            else:
                result = execute_pipeline(params)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def main() -> None:
    host, port = "127.0.0.1", 8000
    server = ThreadingHTTPServer((host, port), FactorGraphHandler)
    print(f"Serving Factor-Graph v1 Web UI at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
