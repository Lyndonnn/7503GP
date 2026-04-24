from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir
from src.utils.plotting import plot_heatmap, plot_pareto_frontier, plot_quality_vs_budget


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-style plots from experiment CSVs.")
    parser.add_argument("--results-csv", type=Path, nargs="+", required=True, help="One or more result CSV files.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "figures")
    parser.add_argument("--heatmap-budget", type=int, default=8)
    parser.add_argument("--heatmap-metric", type=str, default="psnr")
    parser.add_argument("--quality-metric", type=str, default="psnr")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    dataframe = pd.concat([pd.read_csv(path) for path in args.results_csv], ignore_index=True)
    plot_pareto_frontier(dataframe, args.output_dir / "pareto_frontier.png")
    plot_heatmap(dataframe, budget=args.heatmap_budget, metric=args.heatmap_metric, output_path=args.output_dir / f"heatmap_B{args.heatmap_budget}.png")
    plot_quality_vs_budget(dataframe, metric=args.quality_metric, output_path=args.output_dir / "quality_vs_budget.png")
    print(f"Saved figures to {args.output_dir}")


if __name__ == "__main__":
    main()
