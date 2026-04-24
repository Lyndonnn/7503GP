from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

try:
    import yaml
except ImportError:  # pragma: no cover - handled at runtime with a clear error.
    yaml = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def ensure_dir(path: Union[str, Path]) -> Path:
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def resolve_path(
    path: Optional[Union[str, Path]],
    base_dir: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    if base_dir is not None:
        return Path(base_dir).joinpath(candidate).resolve()
    return project_path(str(candidate)).resolve()


def load_yaml(path: Union[str, Path]) -> dict[str, Any]:
    if yaml is None:
        raise ImportError("PyYAML is required to load config files. Install `pyyaml` first.")
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at {path}, found {type(data).__name__}.")
    return data


def save_yaml(data: dict[str, Any], path: Union[str, Path]) -> None:
    if yaml is None:
        raise ImportError("PyYAML is required to write config files. Install `pyyaml` first.")
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def load_json(path: Union[str, Path]) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}, found {type(data).__name__}.")
    return data


def save_json(data: dict[str, Any], path: Union[str, Path]) -> None:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def list_image_files(directory: Union[str, Path]) -> list[Path]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    files = sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"No images found under: {root}")
    return files


def read_image(path: Union[str, Path]) -> Image.Image:
    return Image.open(path).convert("RGB")


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    return TF.to_tensor(image).float()


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    if image.ndim == 4:
        image = image.squeeze(0)
    image = image.detach().cpu().clamp(0.0, 1.0)
    array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def save_tensor_image(image: torch.Tensor, path: Union[str, Path]) -> None:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    tensor_to_pil(image).save(output_path)


def flatten_dict(prefix: str, data: dict[str, Any]) -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in data.items():
        joined = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_dict(joined, value))
        else:
            flattened[joined] = value
    return flattened


def write_text(path: Union[str, Path], content: str) -> None:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    output_path.write_text(content, encoding="utf-8")


def format_cli_kv(items: Iterable[tuple[str, Any]]) -> str:
    return " ".join(f"--{key} {value}" for key, value in items if value is not None)
