"""Metric and report helpers shared by the evaluators."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.dataset_io import write_json

# One table row: (method name, {metric key: value or None when the metric does not apply}).
MetricRow = tuple[str, dict[str, "float | None"]]


def rmse(errors: np.ndarray) -> float:
    """Root-mean-square of an array of errors."""
    return float(np.sqrt(np.mean(errors**2)))


def position_only_metrics(pos_err: np.ndarray, metric_keys: list[str]) -> dict[str, float | None]:
    """Metrics of a sensor that only measures position (raw GPS): all other entries are None."""
    metrics: dict[str, float | None] = dict.fromkeys(metric_keys)
    metrics["pos_rmse_m"] = rmse(pos_err)
    metrics["pos_max_err_m"] = float(np.max(pos_err))
    return metrics


def format_metrics_table(columns: list[tuple[str, str]], rows: list[MetricRow]) -> str:
    """Format evaluation results as a Markdown table.

    ``columns`` lists ``(metric key, column title)`` in display order. Values are printed
    with three decimals and missing values as ``N/A``.
    """
    titles = [title for _, title in columns]
    lines = [
        "| Method | " + " | ".join(titles) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name, metrics in rows:
        cells = [
            f"{metrics[key]:.3f}" if metrics[key] is not None else "N/A" for key, _ in columns
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_report(
    results: dict[str, dict[str, float | None]],
    table: str,
    table_path: Path | None,
    report_path: Path | None,
) -> None:
    """Optionally write the Markdown table and the JSON report."""
    if table_path is not None:
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(table + "\n", encoding="utf-8")
    if report_path is not None:
        write_json(report_path, results)
