from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.plotting import build_qualitative_panel


def parse_method_dirs(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("Each --method-dir entry must use the form label=/path/to/images")
        label, directory = value.split("=", 1)
        parsed[label] = Path(directory)
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a qualitative comparison panel.")
    parser.add_argument("--method-dir", nargs="+", required=True, help="Entries of the form label=/path/to/images.")
    parser.add_argument("--images", nargs="*", default=None, help="Specific image filenames to include.")
    parser.add_argument("--output-path", type=Path, default=ROOT / "outputs" / "figures" / "qualitative_panel.png")
    args = parser.parse_args()

    method_dirs = parse_method_dirs(args.method_dir)
    common_names = None
    for directory in method_dirs.values():
        image_names = {path.name for path in directory.glob("*") if path.is_file()}
        common_names = image_names if common_names is None else common_names & image_names
    if not common_names:
        raise ValueError("No common image filenames were found across the provided method directories.")

    selected = args.images or sorted(common_names)[:4]
    image_paths_by_method = {
        label: [directory / name for name in selected if (directory / name).exists()]
        for label, directory in method_dirs.items()
    }
    build_qualitative_panel(image_paths_by_method, args.output_path)
    print(f"Saved qualitative panel to {args.output_path}")


if __name__ == "__main__":
    main()
