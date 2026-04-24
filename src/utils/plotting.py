from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Union

_MPLCONFIGDIR = Path(__file__).resolve().parents[2] / "outputs" / ".mplconfig"
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPLCONFIGDIR))

import matplotlib
import numpy as np
import pandas as pd

from .io import ensure_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _aggregate_results(results: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["method", "B", "K_r", "K_d"]
    return (
        results.groupby(group_cols, dropna=False)[["runtime_ms", "psnr", "ssim", "lpips"]]
        .mean()
        .reset_index()
        .sort_values(group_cols)
    )


def _pareto_frontier(points: pd.DataFrame) -> pd.DataFrame:
    ordered = points.sort_values(["runtime_ms", "psnr"], ascending=[True, False]).reset_index(drop=True)
    frontier_rows = []
    best_quality = -np.inf
    for _, row in ordered.iterrows():
        if row["psnr"] > best_quality:
            frontier_rows.append(row)
            best_quality = row["psnr"]
    return pd.DataFrame(frontier_rows)


def plot_pareto_frontier(results: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    aggregated = _aggregate_results(results)
    frontier = _pareto_frontier(aggregated)
    output = Path(output_path)
    ensure_dir(output.parent)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(aggregated["runtime_ms"], aggregated["psnr"], alpha=0.65)
    ax.plot(frontier["runtime_ms"], frontier["psnr"], linewidth=2.0)
    ax.set_xlabel("Runtime (ms / image)")
    ax.set_ylabel("PSNR")
    ax.set_title("Pareto Frontier")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def plot_heatmap(results: pd.DataFrame, budget: int, metric: str, output_path: Union[str, Path]) -> Path:
    subset = results[results["B"] == budget].copy()
    if subset.empty:
        raise ValueError(f"No rows found for budget B={budget}.")
    subset = subset.groupby(["K_d", "K_r"])[metric].mean().reset_index()

    max_budget = int(subset[["K_r", "K_d"]].max().max())
    heatmap = np.full((max_budget + 1, max_budget + 1), np.nan, dtype=np.float32)
    for _, row in subset.iterrows():
        heatmap[int(row["K_d"]), int(row["K_r"])] = float(row[metric])

    output = Path(output_path)
    ensure_dir(output.parent)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(heatmap, origin="lower", interpolation="nearest")
    ax.set_xlabel("K_r")
    ax.set_ylabel("K_d")
    ax.set_title(f"{metric.upper()} Heatmap (B={budget})")
    fig.colorbar(image, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def plot_quality_vs_budget(results: pd.DataFrame, metric: str, output_path: Union[str, Path]) -> Path:
    aggregated = _aggregate_results(results)
    best = aggregated.sort_values(metric, ascending=False).groupby(["method", "B"], as_index=False).first()

    output = Path(output_path)
    ensure_dir(output.parent)
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, method_df in best.groupby("method"):
        method_df = method_df.sort_values("B")
        ax.plot(method_df["B"], method_df[metric], marker="o", label=method)
    ax.set_xlabel("Budget B")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"Best {metric.upper()} vs Budget")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output


def build_qualitative_panel(
    image_paths_by_method: dict[str, Iterable[Path]],
    output_path: Union[str, Path],
    title: str = "Qualitative Comparison",
) -> Path:
    from PIL import Image

    methods = list(image_paths_by_method.keys())
    rows = max(len(list(paths)) for paths in image_paths_by_method.values())
    normalized_paths = {method: list(paths) for method, paths in image_paths_by_method.items()}

    output = Path(output_path)
    ensure_dir(output.parent)
    fig, axes = plt.subplots(rows, len(methods), figsize=(4 * len(methods), 4 * rows))
    axes_array = np.array(axes, dtype=object).reshape(rows, len(methods))

    for col, method in enumerate(methods):
        for row in range(rows):
            ax = axes_array[row, col]
            ax.axis("off")
            paths = normalized_paths[method]
            if row >= len(paths):
                continue
            image = Image.open(paths[row]).convert("RGB")
            ax.imshow(image)
            if row == 0:
                ax.set_title(method)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output
