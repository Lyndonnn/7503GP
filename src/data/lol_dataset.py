from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import torch
from torch.utils.data import Dataset

from src.utils.io import list_image_files, pil_to_tensor, read_image


@dataclass(frozen=True)
class LOLPairRecord:
    name: str
    low_path: Path
    high_path: Path


def _normalize_key(path: Path) -> str:
    return path.stem.lower()


def _pad_to_model_size(image: torch.Tensor, min_size: int, block_size: int = 8) -> tuple[torch.Tensor, int, int]:
    _, height, width = image.shape
    padded_height = max(height, min_size)
    padded_width = max(width, min_size)
    if padded_height % block_size:
        padded_height += block_size - (padded_height % block_size)
    if padded_width % block_size:
        padded_width += block_size - (padded_width % block_size)
    pad_bottom = padded_height - height
    pad_right = padded_width - width
    padded = torch.nn.functional.pad(image, (0, pad_right, 0, pad_bottom), mode="constant", value=0.0)
    return padded, pad_bottom, pad_right


class LOLPairDataset(Dataset):
    def __init__(
        self,
        low_dir: Optional[Union[str, Path]] = None,
        high_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        min_size: int = 256,
        max_items: Optional[int] = None,
    ) -> None:
        if manifest_path is None and (low_dir is None or high_dir is None):
            raise ValueError("Provide either low/high directories or a manifest CSV.")
        self.min_size = min_size
        self.records = self._load_records(low_dir=low_dir, high_dir=high_dir, manifest_path=manifest_path)
        if max_items is not None:
            self.records = self.records[:max_items]
        if not self.records:
            raise ValueError("The LOL dataset loader found zero paired samples.")

    @staticmethod
    def _load_records(
        low_dir: Optional[Union[str, Path]],
        high_dir: Optional[Union[str, Path]],
        manifest_path: Optional[Union[str, Path]],
    ) -> list[LOLPairRecord]:
        if manifest_path is not None:
            records: list[LOLPairRecord] = []
            with Path(manifest_path).open("r", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    records.append(
                        LOLPairRecord(
                            name=row["image_name"],
                            low_path=Path(row["low_path"]),
                            high_path=Path(row["high_path"]),
                        )
                    )
            return records

        low_files = list_image_files(low_dir)
        high_files = list_image_files(high_dir)
        high_lookup = {_normalize_key(path): path for path in high_files}

        records = []
        for low_path in low_files:
            key = _normalize_key(low_path)
            if key not in high_lookup:
                raise FileNotFoundError(f"Missing GT pair for {low_path.name} under {high_dir}.")
            records.append(LOLPairRecord(name=low_path.name, low_path=low_path, high_path=high_lookup[key]))
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        low_image = pil_to_tensor(read_image(record.low_path))
        high_image = pil_to_tensor(read_image(record.high_path))
        if low_image.shape != high_image.shape:
            raise ValueError(f"Shape mismatch for {record.name}: {low_image.shape} vs {high_image.shape}.")
        padded_low, pad_bottom, pad_right = _pad_to_model_size(low_image, min_size=self.min_size)
        padded_high, _, _ = _pad_to_model_size(high_image, min_size=self.min_size)
        _, height, width = low_image.shape
        return {
            "name": record.name,
            "low": padded_low,
            "high": padded_high,
            "original_height": height,
            "original_width": width,
            "pad_bottom": pad_bottom,
            "pad_right": pad_right,
            "low_path": str(record.low_path),
            "high_path": str(record.high_path),
        }
