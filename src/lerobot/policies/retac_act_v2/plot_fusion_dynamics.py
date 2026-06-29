#!/usr/bin/env python3

"""Plot fusion alpha and modality reliability dynamics from training or inference logs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METRIC_SPECS = [
    ("fusion_alpha", "Fusion Alpha", "tab:blue"),
    ("visual_reliability", "Visual Reliability", "tab:orange"),
    ("tactile_reliability", "Tactile Reliability", "tab:green"),
]

KEY_ALIASES = {
    "episode_idx": ["EpisodeIdx", "episode_idx", "episode", "Episode"],
    "phase_step_idx": [
        "EpisodeStep",
        "episode_step",
        "step_in_episode",
        "frame_idx",
        "frame_index",
        "timestep",
        "time_idx",
        "ModelCallIdx",
        "model_call_idx",
    ],
    "train_step_idx": [
        "TrainStep",
        "train_step",
        "global_step",
        "step",
        "Step",
        "ModelCallIdx",
        "model_call_idx",
        "EpisodeStep",
        "episode_step",
    ],
    "fusion_alpha": [
        "FusionAlpha",
        "fusion_alpha",
        "train/fusion_alpha",
        "eval/fusion_alpha",
        "metrics/fusion_alpha",
        "loss_dict.fusion_alpha",
        "Alpha",
        "alpha",
    ],
    "visual_reliability": [
        "VisualReliability",
        "visual_reliability",
        "train/visual_reliability",
        "eval/visual_reliability",
        "metrics/visual_reliability",
        "loss_dict.visual_reliability",
    ],
    "tactile_reliability": [
        "TactileReliability",
        "tactile_reliability",
        "train/tactile_reliability",
        "eval/tactile_reliability",
        "metrics/tactile_reliability",
        "loss_dict.tactile_reliability",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Input CSV/JSONL files or directories.")
    parser.add_argument(
        "--mode",
        choices=["phase", "step"],
        default="phase",
        help="Plot against normalized episode phase or raw step/model-call index.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("fusion_dynamics.png"),
        help="Output figure path.",
    )
    parser.add_argument(
        "--aggregate-csv",
        type=Path,
        default=None,
        help="Optional path to save aggregated mean/std curves as CSV.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=101,
        help="Number of phase bins used for aggregation in phase mode.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.18,
        help="Line alpha for individual episode traces.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan directories for matching CSV/JSONL files.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Fusion Dynamics Over Episode Phase",
        help="Figure title.",
    )
    return parser.parse_args()


def require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required for plotting fusion dynamics. "
            "Install it in your runtime environment with `pip install matplotlib`."
        ) from exc
    return plt


def require_numpy():
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "numpy is required for fusion dynamics analysis. "
            "Install it in your runtime environment with `pip install numpy`."
        ) from exc
    return np


def discover_files(inputs: list[str], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for raw_path in inputs:
        path = Path(raw_path)
        if path.is_file():
            files.append(path)
            continue
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        pattern = "**/*" if recursive else "*"
        for candidate in path.glob(pattern):
            if candidate.is_file() and candidate.suffix.lower() in {".csv", ".jsonl"}:
                files.append(candidate)
    files = sorted(dict.fromkeys(files))
    if not files:
        raise FileNotFoundError("No CSV/JSONL files found from the provided inputs.")
    return files


def pick_value(row: dict[str, str | int | float], aliases: list[str]) -> str | int | float | None:
    for key in aliases:
        if key in row and row[key] not in ("", None):
            return row[key]
    return None


def to_float(value: str | int | float | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_int(value: str | int | float | None, default: int) -> int:
    if value is None:
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_rows(file_path: Path) -> list[dict[str, float | int | str]]:
    if file_path.suffix.lower() == ".csv":
        with file_path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    rows = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(flatten_mapping(json.loads(line)))
    return rows


def flatten_mapping(
    value: dict[str, float | int | str | dict],
    prefix: str = "",
) -> dict[str, float | int | str]:
    flattened: dict[str, float | int | str] = {}
    for key, item in value.items():
        flat_key = f"{prefix}{key}"
        if isinstance(item, dict):
            flattened.update(flatten_mapping(item, prefix=f"{flat_key}."))
        else:
            flattened[flat_key] = item
    return flattened


def normalize_records(files: list[Path], mode: str) -> list[dict[str, float | int | str]]:
    records: list[dict[str, float | int | str]] = []
    step_key = "phase_step_idx" if mode == "phase" else "train_step_idx"
    for file_idx, file_path in enumerate(files):
        raw_rows = load_rows(file_path)
        for row_idx, row in enumerate(raw_rows):
            episode_idx = to_int(pick_value(row, KEY_ALIASES["episode_idx"]), default=file_idx)
            step_idx = to_int(pick_value(row, KEY_ALIASES[step_key]), default=row_idx)
            normalized = {
                "source_file": str(file_path),
                "episode_idx": episode_idx,
                "step_idx": step_idx,
            }
            for metric_name, _, _ in METRIC_SPECS:
                normalized[metric_name] = to_float(pick_value(row, KEY_ALIASES[metric_name]))
            records.append(normalized)
    if not records:
        raise ValueError("No valid records were found in the supplied files.")
    return records


def group_by_episode(records: list[dict[str, float | int | str]]) -> dict[tuple[str, int], list[dict[str, float | int | str]]]:
    grouped: dict[tuple[str, int], list[dict[str, float | int | str]]] = {}
    for record in records:
        key = (str(record["source_file"]), int(record["episode_idx"]))
        grouped.setdefault(key, []).append(record)
    for episode_records in grouped.values():
        episode_records.sort(key=lambda row: int(row["step_idx"]))
    return grouped


def build_phase_curves(
    grouped_records: dict[tuple[str, int], list[dict[str, float | int | str]]],
    bins: int,
) -> tuple[np.ndarray, dict[str, list[np.ndarray]], list[tuple[np.ndarray, dict[str, np.ndarray]]]]:
    np = require_numpy()
    phase_grid = np.linspace(0.0, 1.0, bins)
    aggregated_curves = {metric_name: [] for metric_name, _, _ in METRIC_SPECS}
    per_episode_curves: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []

    for episode_records in grouped_records.values():
        step_values = np.asarray([int(row["step_idx"]) for row in episode_records], dtype=float)
        max_step = step_values.max() if len(step_values) > 0 else 0.0
        if max_step > 0:
            x_values = step_values / max_step
        else:
            x_values = np.zeros_like(step_values)

        metric_curves: dict[str, np.ndarray] = {}
        for metric_name, _, _ in METRIC_SPECS:
            y_values = np.asarray(
                [row[metric_name] if row[metric_name] is not None else np.nan for row in episode_records],
                dtype=float,
            )
            valid_mask = np.isfinite(y_values)
            if valid_mask.sum() == 0:
                continue
            if valid_mask.sum() == 1:
                metric_curves[metric_name] = np.full_like(phase_grid, y_values[valid_mask][0], dtype=float)
            else:
                metric_curves[metric_name] = np.interp(
                    phase_grid,
                    x_values[valid_mask],
                    y_values[valid_mask],
                )
                aggregated_curves[metric_name].append(metric_curves[metric_name])
        per_episode_curves.append((x_values, metric_curves))
    return phase_grid, aggregated_curves, per_episode_curves


def build_step_series(
    grouped_records: dict[tuple[str, int], list[dict[str, float | int | str]]]
) -> tuple[list[tuple[np.ndarray, dict[str, np.ndarray]]], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    np = require_numpy()
    per_episode_series: list[tuple[np.ndarray, dict[str, np.ndarray]]] = []
    metric_points = {metric_name: {} for metric_name, _, _ in METRIC_SPECS}

    for episode_records in grouped_records.values():
        x_values = np.asarray([int(row["step_idx"]) for row in episode_records], dtype=float)
        metric_series: dict[str, np.ndarray] = {}
        for metric_name, _, _ in METRIC_SPECS:
            y_values = np.asarray(
                [row[metric_name] if row[metric_name] is not None else np.nan for row in episode_records],
                dtype=float,
            )
            valid_mask = np.isfinite(y_values)
            if valid_mask.sum() == 0:
                continue
            metric_series[metric_name] = y_values
            for x, y in zip(x_values[valid_mask], y_values[valid_mask], strict=False):
                metric_points[metric_name].setdefault(int(x), []).append(float(y))
        per_episode_series.append((x_values, metric_series))

    aggregated = {}
    for metric_name, point_dict in metric_points.items():
        if not point_dict:
            continue
        sorted_steps = np.asarray(sorted(point_dict.keys()), dtype=float)
        means = np.asarray([np.mean(point_dict[int(step)]) for step in sorted_steps], dtype=float)
        stds = np.asarray([np.std(point_dict[int(step)]) for step in sorted_steps], dtype=float)
        aggregated[metric_name] = (sorted_steps, means, stds)
    return per_episode_series, aggregated


def save_aggregate_csv(
    output_path: Path,
    x_values: np.ndarray,
    aggregates: dict[str, tuple[np.ndarray, np.ndarray]],
    x_column: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [x_column]
    for metric_name, _, _ in METRIC_SPECS:
        if metric_name in aggregates:
            fieldnames.extend([f"{metric_name}_mean", f"{metric_name}_std"])
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, x in enumerate(x_values):
            row = {x_column: float(x)}
            for metric_name, _, _ in METRIC_SPECS:
                if metric_name not in aggregates:
                    continue
                mean_values, std_values = aggregates[metric_name]
                row[f"{metric_name}_mean"] = float(mean_values[idx])
                row[f"{metric_name}_std"] = float(std_values[idx])
            writer.writerow(row)


def plot_phase_mode(
    grouped_records: dict[tuple[str, int], list[dict[str, float | int | str]]],
    args: argparse.Namespace,
) -> None:
    plt = require_matplotlib()
    phase_grid, aggregated_curves, per_episode_curves = build_phase_curves(grouped_records, bins=args.bins)
    available_metrics = [metric for metric, curves in aggregated_curves.items() if curves]
    if not available_metrics:
        raise ValueError("No valid fusion metrics found for phase plotting.")

    fig, axes = plt.subplots(len(available_metrics), 1, figsize=(11, 3.6 * len(available_metrics)), sharex=True)
    if len(available_metrics) == 1:
        axes = [axes]

    aggregate_for_csv: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for axis, metric_name in zip(axes, available_metrics, strict=False):
        label = next(label for name, label, _ in METRIC_SPECS if name == metric_name)
        color = next(color for name, _, color in METRIC_SPECS if name == metric_name)

        for x_values, metric_curves in per_episode_curves:
            if metric_name in metric_curves:
                axis.plot(phase_grid, metric_curves[metric_name], color=color, alpha=args.alpha, linewidth=1.0)

        stacked = np.vstack(aggregated_curves[metric_name])
        mean_curve = stacked.mean(axis=0)
        std_curve = stacked.std(axis=0)
        aggregate_for_csv[metric_name] = (mean_curve, std_curve)

        axis.plot(phase_grid, mean_curve, color=color, linewidth=2.5, label=label)
        axis.fill_between(phase_grid, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.22)
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best")

    axes[-1].set_xlabel("Normalized Episode Phase")
    fig.suptitle(args.title)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    if args.aggregate_csv is not None:
        save_aggregate_csv(args.aggregate_csv, phase_grid, aggregate_for_csv, x_column="phase")


def plot_step_mode(
    grouped_records: dict[tuple[str, int], list[dict[str, float | int | str]]],
    args: argparse.Namespace,
) -> None:
    plt = require_matplotlib()
    per_episode_series, aggregated = build_step_series(grouped_records)
    available_metrics = [metric_name for metric_name in aggregated]
    if not available_metrics:
        raise ValueError("No valid fusion metrics found for step plotting.")

    fig, axes = plt.subplots(len(available_metrics), 1, figsize=(11, 3.6 * len(available_metrics)), sharex=True)
    if len(available_metrics) == 1:
        axes = [axes]

    for axis, metric_name in zip(axes, available_metrics, strict=False):
        label = next(label for name, label, _ in METRIC_SPECS if name == metric_name)
        color = next(color for name, _, color in METRIC_SPECS if name == metric_name)

        for x_values, metric_series in per_episode_series:
            if metric_name in metric_series:
                axis.plot(x_values, metric_series[metric_name], color=color, alpha=args.alpha, linewidth=1.0)

        x_points, mean_values, std_values = aggregated[metric_name]
        axis.plot(x_points, mean_values, color=color, linewidth=2.5, label=label)
        axis.fill_between(x_points, mean_values - std_values, mean_values + std_values, color=color, alpha=0.22)
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best")

    axes[-1].set_xlabel("Training Step / Model Call Index")
    fig.suptitle(args.title.replace("Episode Phase", "Step"))
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)

    if args.aggregate_csv is not None:
        save_rows = {}
        base_x = None
        for metric_name, (x_points, mean_values, std_values) in aggregated.items():
            if base_x is None:
                base_x = x_points
            save_rows[metric_name] = (mean_values, std_values)
        if base_x is not None:
            save_aggregate_csv(args.aggregate_csv, base_x, save_rows, x_column="step")


def main() -> None:
    try:
        args = parse_args()
        files = discover_files(args.inputs, recursive=args.recursive)
        records = normalize_records(files, mode=args.mode)
        grouped_records = group_by_episode(records)

        if args.mode == "phase":
            plot_phase_mode(grouped_records, args)
        else:
            plot_step_mode(grouped_records, args)

        print(f"Saved figure to {args.output}")
        if args.aggregate_csv is not None:
            print(f"Saved aggregate CSV to {args.aggregate_csv}")
    except (FileNotFoundError, ValueError, ModuleNotFoundError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
