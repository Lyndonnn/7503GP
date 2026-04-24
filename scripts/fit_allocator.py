from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.allocator import StageAllocator
from src.utils.io import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the KKT-style stage allocator from pilot grid results.")
    parser.add_argument("--grid-csv", type=Path, default=ROOT / "outputs" / "results" / "grid" / "all_results.csv")
    parser.add_argument("--metric", type=str, default="psnr")
    parser.add_argument("--pilot-method", type=str, default="grid")
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 6, 8, 10])
    parser.add_argument("--output-json", type=Path, default=ROOT / "outputs" / "allocator" / "allocator_psnr.json")
    parser.add_argument("--output-csv", type=Path, default=ROOT / "outputs" / "allocator" / "allocator_choices.csv")
    args = parser.parse_args()

    results = pd.read_csv(args.grid_csv)
    allocator = StageAllocator.fit_from_dataframe(
        results=results,
        metric_name=args.metric,
        pilot_method=args.pilot_method,
        budgets=args.budgets,
        source_csv=str(args.grid_csv),
    )
    ensure_dir(args.output_json.parent)
    allocator.save(args.output_json)

    choices = pd.DataFrame([allocator.allocate_budget(budget) for budget in args.budgets])
    choices.to_csv(args.output_csv, index=False)
    print(f"Saved allocator parameters to {args.output_json}")
    print(f"Saved allocator choices to {args.output_csv}")


if __name__ == "__main__":
    main()
