from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.rddm_wrapper import run_inference
from src.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FISTA-style denoising-stage sampler.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "lolv1_fista.yaml")
    parser.add_argument("--input-dir", type=str, default=None)
    parser.add_argument("--gt-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "results" / "fista")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--budget", type=int, default=None)
    parser.add_argument("--k-r", type=int, default=None)
    parser.add_argument("--k-d", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--disable-stochastic-noise", action="store_true")
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--no-save-images", action="store_true")
    args = parser.parse_args()

    config = load_yaml(args.config)
    input_dir = args.input_dir or config["data"]["low_dir"]
    gt_dir = args.gt_dir or config["data"]["high_dir"]
    budget = args.budget or int(config["inference"].get("default_budget", 8))
    k_r = args.k_r if args.k_r is not None else int(config["inference"].get("default_K_r", budget // 2))
    k_d = args.k_d if args.k_d is not None else int(config["inference"].get("default_K_d", budget - k_r))
    if k_r + k_d != budget:
        raise ValueError(f"K_r + K_d must equal budget. Received {k_r} + {k_d} != {budget}.")

    dataframe = run_inference(
        input_dir=input_dir,
        output_dir=str(args.output_dir),
        sampler_mode="fista",
        budget_B=budget,
        K_r=k_r,
        K_d=k_d,
        seed=args.seed,
        save_images=not args.no_save_images,
        config_path=args.config,
        gt_dir=gt_dir,
        checkpoint_path=args.checkpoint,
        smoke_test=args.smoke_test,
        disable_stochastic_noise=args.disable_stochastic_noise,
        compute_lpips=False if args.skip_lpips else None,
    )
    print(f"Saved {len(dataframe)} FISTA rows to {args.output_dir}")


if __name__ == "__main__":
    main()
