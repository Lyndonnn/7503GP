from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.lol_dataset import LOLPairDataset
from src.utils.io import ensure_dir


def find_eval_dirs(source_root: Path) -> tuple[Path, Path]:
    candidates = [
        (source_root / "eval15" / "low", source_root / "eval15" / "high"),
        (source_root / "low", source_root / "high"),
        (source_root / "test" / "low", source_root / "test" / "high"),
    ]
    for low_dir, high_dir in candidates:
        if low_dir.exists() and high_dir.exists():
            return low_dir, high_dir
    raise FileNotFoundError(
        "Could not locate LOLv1 test folders. Expected one of: "
        "`eval15/{low,high}`, `{low,high}`, or `test/{low,high}`."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate LOLv1 layout and write a paired manifest CSV.")
    parser.add_argument("--source-root", type=Path, required=True, help="Root of the LOLv1 dataset.")
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=ROOT / "data" / "lolv1" / "lolv1_test_manifest.csv",
        help="Output CSV path.",
    )
    args = parser.parse_args()

    low_dir, high_dir = find_eval_dirs(args.source_root.resolve())
    dataset = LOLPairDataset(low_dir=low_dir, high_dir=high_dir)
    ensure_dir(args.manifest_path.parent)

    with args.manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_name", "low_path", "high_path"])
        writer.writeheader()
        for record in dataset.records:
            writer.writerow(
                {
                    "image_name": record.name,
                    "low_path": str(record.low_path.resolve()),
                    "high_path": str(record.high_path.resolve()),
                }
            )
    print(f"Wrote {len(dataset)} paired samples to {args.manifest_path}")


if __name__ == "__main__":
    main()
