from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.rddm_wrapper import run_inference
from src.utils.io import ensure_dir, load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run allocator-selected stage splits with the FISTA sampler.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "lolv1_allocator.yaml")
    parser.add_argument("--input-dir", type=str, default=None)
    parser.add_argument("--gt-dir", type=str, default=None)
    parser.add_argument("--allocator-json", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "results" / "allocator")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--disable-stochastic-noise", action="store_true")
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--no-save-images", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    input_dir = args.input_dir or config["data"]["low_dir"]
    gt_dir = args.gt_dir or config["data"]["high_dir"]
    budgets = args.budgets or list(config["inference"].get("budgets", [4, 6, 8, 10]))
    allocator_json = args.allocator_json or Path(config["paths"]["allocator_json"])

    all_frames: list[pd.DataFrame] = []
    ensure_dir(args.output_root)
    for budget in budgets:
        run_dir = args.output_root / f"B{budget}"
        frame = run_inference(
            input_dir=input_dir,
            output_dir=str(run_dir),
            sampler_mode="allocator",
            budget_B=budget,
            seed=args.seed,
            save_images=not args.no_save_images,
            config_path=args.config,
            gt_dir=gt_dir,
            checkpoint_path=args.checkpoint,
            allocator_json=allocator_json,
            smoke_test=args.smoke_test,
            disable_stochastic_noise=args.disable_stochastic_noise,
            compute_lpips=False if args.skip_lpips else None,
        )
        all_frames.append(frame)

    merged = pd.concat(all_frames, ignore_index=True)
    merged.to_csv(args.output_root / "all_results.csv", index=False)
    (
        merged.groupby(["method", "B", "K_r", "K_d"], dropna=False)[["runtime_ms", "psnr", "ssim", "lpips"]]
        .mean()
        .reset_index()
        .to_csv(args.output_root / "summary_results.csv", index=False)
    )
    print(f"Saved allocator results to {args.output_root / 'all_results.csv'}")


if __name__ == "__main__":
    main()
