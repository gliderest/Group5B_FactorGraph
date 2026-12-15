"""Local web server to run the v1 (offline) and v2 (real-time) Factor-Graph demos interactively.

Routes:
- ``GET  /``                   the single-page UI (``index.html``)
- ``POST /api/run``            run v1, or v2 when ``"version": "v2"``, and return one JSON result
- ``POST /api/run_v2_stream``  run v2 and stream progress as newline-delimited JSON (NDJSON)
"""

from __future__ import annotations

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):  # run as `python src/web/app.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.algorithm.advanced_factor_graph import run_advanced_fusion
from src.algorithm.realtime_factor_graph_v2 import (
    pack_xyz,
    simulate_closed_loop_drone,
    simulate_closed_loop_drone_stream,
)
from src.common.dataset_io import read_table
from src.common.ins3d import POS, imu_dead_reckoning_3d, initial_state_from_ground_truth
from src.data_generator.advanced_generator import generate_advanced_dataset
from src.evaluator.advanced_evaluator import evaluate_advanced

WEB_DIR = Path(__file__).resolve().parent
WORK_DIR = Path("artifacts/web_run")
PLOT_STRIDE = 5  # send every 5th trajectory point to the browser


def _xyz_dict(arr: np.ndarray, stride: int = 1) -> dict[str, list[float]]:
    """Pack every ``stride``-th row of an (N, 3) array as rounded x/y/z lists."""
    return pack_xyz(arr[::stride])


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

    imu = read_table(dataset_dir / "imu.csv")
    gps = read_table(dataset_dir / "gps.csv")
    gt = read_table(dataset_dir / "ground_truth.csv")
    est = read_table(est_csv)

    # Raw IMU dead reckoning, shown for comparison.
    init_state = initial_state_from_ground_truth(gt[0])
    dr_xyz = imu_dead_reckoning_3d(imu[:, 0], imu[:, 1:4], imu[:, 4:7], init_state)[:, POS]

    return {
        "elapsed_s": time.perf_counter() - t0,
        "metrics": metrics,
        "gt_xyz": _xyz_dict(gt[:, 1:4], stride=PLOT_STRIDE),
        "dr_xyz": _xyz_dict(dr_xyz, stride=PLOT_STRIDE),
        "gps_xyz": _xyz_dict(gps[:, 1:4], stride=1),
        "est_xyz": _xyz_dict(est[:, 1:4], stride=PLOT_STRIDE),
    }


def _v2_simulation_kwargs(params: dict[str, Any]) -> dict[str, Any]:
    """Translate request parameters into arguments of the v2 closed-loop simulation.

    The web UI uses a 12-keyframe window by default (the command-line tool uses 16).
    """
    return {
        "mode": str(params.get("mode", "preset")),
        "preset_name": str(params.get("preset_name", "spiral_3d")),
        "x_expr": str(params.get("x_expr", "25*cos(0.2*t)")),
        "y_expr": str(params.get("y_expr", "25*sin(0.2*t)")),
        "z_expr": str(params.get("z_expr", "10 + 0.3*t")),
        "duration_s": float(params.get("duration_s", 25.0)),
        "seed": int(params.get("seed", 42)),
        "gps_outages": params.get("gps_outages", [[8.0, 13.0]]),
        "gps_outlier_prob": float(params.get("gps_outlier_prob", 0.06)),
        "window_size": int(params.get("window_size", 12)),
        "output_dir": WORK_DIR / "v2_demo",
    }


def execute_v2_realtime(params: dict[str, Any]) -> dict[str, Any]:
    """Run v2 real-time sliding-window Factor Graph closed-loop drone stabilization."""
    t0 = time.perf_counter()
    res = simulate_closed_loop_drone(**_v2_simulation_kwargs(params))
    return {
        "version": "v2",
        "elapsed_s": time.perf_counter() - t0,
        "metrics": res["metrics"],
        "ref_xyz": _xyz_dict(res["p_ref"], stride=PLOT_STRIDE),
        "nofg_xyz": _xyz_dict(res["p_no_fg"], stride=PLOT_STRIDE),
        "fgv2_xyz": _xyz_dict(res["p_fg_v2"], stride=PLOT_STRIDE),
        "gps_xyz": _xyz_dict(res["p_gps"], stride=1),
    }


class FactorGraphHandler(BaseHTTPRequestHandler):
    # ------------------------------------------------------------------ helpers
    def _read_json_body(self) -> Any:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _send_body(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send_body(status, "application/json; charset=utf-8", json.dumps(payload).encode("utf-8"))

    def _write_ndjson_line(self, event: dict[str, Any]) -> None:
        self.wfile.write((json.dumps(event) + "\n").encode("utf-8"))
        self.wfile.flush()

    # ------------------------------------------------------------------- routes
    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_body(200, "text/html; charset=utf-8", (WEB_DIR / "index.html").read_bytes())
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path not in ("/api/run", "/api/run_v2_stream"):
            self.send_error(404)
            return
        try:
            params = self._read_json_body()
            if self.path == "/api/run_v2_stream":
                self._handle_v2_stream(params)
            elif params.get("version") == "v2":
                self._send_json(200, execute_v2_realtime(params))
            else:
                self._send_json(200, execute_pipeline(params))
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})

    def _handle_v2_stream(self, params: dict[str, Any]) -> None:
        """Stream the v2 simulation as NDJSON, paced to ``playback_speed`` times real time.

        A speed of 0 (or less) sends chunks as fast as they are computed. Errors raised
        after the response has started are reported as a final ``{"type": "error"}`` line.
        """
        t0 = time.perf_counter()
        speed = float(params.get("playback_speed", 1.0))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        try:
            stream = simulate_closed_loop_drone_stream(
                **_v2_simulation_kwargs(params), emit_stride=PLOT_STRIDE
            )
            for event in stream:
                if speed > 0 and event.get("type") == "chunk":
                    # Wait until simulated time (scaled by the speed) catches up with the clock.
                    sim_t = float(event["metrics"]["t_now"])
                    target_wall = sim_t / speed
                    elapsed = time.perf_counter() - t0
                    if target_wall > elapsed:
                        time.sleep(target_wall - elapsed)
                if event.get("type") == "done":
                    event["elapsed_s"] = time.perf_counter() - t0
                self._write_ndjson_line(event)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return  # the browser closed the connection (Stop button)
        except Exception as exc:
            try:
                self._write_ndjson_line({"type": "error", "error": str(exc)})
            except OSError:
                pass


def main() -> None:
    host, port = "127.0.0.1", 8000
    server = ThreadingHTTPServer((host, port), FactorGraphHandler)
    print(f"Serving Factor-Graph v1 Web UI at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
