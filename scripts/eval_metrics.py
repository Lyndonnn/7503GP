from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import list_image_files, pil_to_tensor, read_image
from src.utils.metrics import MetricEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PSNR / SSIM / LPIPS for a directory of predictions.")
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    pred_files = list_image_files(args.pred_dir)
    gt_lookup = {path.name: path for path in list_image_files(args.gt_dir)}
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    evaluator = MetricEvaluator(device=device, compute_lpips=not args.skip_lpips)

    rows = []
    for pred_path in pred_files:
        if pred_path.name not in gt_lookup:
            raise FileNotFoundError(f"Missing GT file for {pred_path.name}.")
        pred = pil_to_tensor(read_image(pred_path)).unsqueeze(0)
        gt = pil_to_tensor(read_image(gt_lookup[pred_path.name])).unsqueeze(0)
        metrics = evaluator.evaluate(pred, gt)
        rows.append({"image_name": pred_path.name, **metrics})

    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(args.output_csv, index=False)
    print(f"Saved metrics to {args.output_csv}")


if __name__ == "__main__":
    main()
