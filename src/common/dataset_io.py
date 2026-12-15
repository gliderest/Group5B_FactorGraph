"""Reading and writing the dataset files (CSV tables with one header row, JSON metadata)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

DATASET_FILES = ["imu.csv", "gps.csv", "ground_truth.csv", "metadata.json"]


def read_table(path: Path | str) -> np.ndarray:
    """Load a numeric CSV file, skipping its header row."""
    return np.loadtxt(path, delimiter=",", skiprows=1)


def write_table(path: Path, header: list[str], rows: np.ndarray) -> None:
    """Write a 2D numeric array to CSV with a header row (full float precision)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows.tolist())


def read_metadata(dataset_dir: Path) -> dict[str, Any]:
    """Load ``metadata.json`` of a dataset folder."""
    return json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    """Write ``payload`` as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def nearest_index(t_grid: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """For every time in ``t_query`` return the index of the closest sample in ``t_grid``."""
    return np.argmin(np.abs(t_grid[:, None] - t_query[None, :]), axis=0)


def validate_dataset_files(dataset_dir: Path, expected_columns: dict[str, int]) -> None:
    """Check that a dataset folder is complete and its CSV tables are well formed.

    ``expected_columns`` maps a CSV file name to its required number of columns. Every table
    must have at least two rows and contain only finite numbers.
    """
    for name in DATASET_FILES:
        path = dataset_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {path}")

    for csv_name, n_columns in expected_columns.items():
        table = read_table(dataset_dir / csv_name)
        if table.ndim != 2 or table.shape[1] != n_columns or table.shape[0] < 2:
            raise ValueError(f"Invalid shape {table.shape} in {csv_name}")
        if not np.all(np.isfinite(table)):
            raise ValueError(f"Non-finite values detected in {csv_name}")
