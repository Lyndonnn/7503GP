from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def tensor_to_numpy_image(image: torch.Tensor) -> np.ndarray:
    if image.ndim == 4:
        image = image.squeeze(0)
    image = image.detach().cpu().clamp(0.0, 1.0)
    return image.permute(1, 2, 0).numpy().astype(np.float32)


def compute_psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    pred_np = tensor_to_numpy_image(prediction)
    target_np = tensor_to_numpy_image(target)
    return float(peak_signal_noise_ratio(target_np, pred_np, data_range=1.0))


def compute_ssim(prediction: torch.Tensor, target: torch.Tensor) -> float:
    pred_np = tensor_to_numpy_image(prediction)
    target_np = tensor_to_numpy_image(target)
    return float(
        structural_similarity(
            target_np,
            pred_np,
            channel_axis=-1,
            data_range=1.0,
        )
    )


@dataclass
class LPIPSMetric:
    device: torch.device
    net: str = "alex"

    def __post_init__(self) -> None:
        try:
            import lpips
        except ImportError as exc:  # pragma: no cover - requires optional dependency.
            raise ImportError(
                "LPIPS is required for evaluation. Install it with `pip install lpips`."
            ) from exc
        try:
            self._lpips = lpips.LPIPS(net=self.net).to(self.device)
        except Exception as exc:  # pragma: no cover - depends on runtime cache/network state.
            raise RuntimeError(
                "LPIPS initialization failed. In offline environments, cache the "
                "torchvision AlexNet weights first or rerun with LPIPS disabled "
                "for smoke testing."
            ) from exc
        self._lpips.eval()

    @torch.no_grad()
    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> float:
        pred = prediction.to(self.device).clamp(0.0, 1.0) * 2.0 - 1.0
        gt = target.to(self.device).clamp(0.0, 1.0) * 2.0 - 1.0
        value = self._lpips(pred, gt)
        return float(value.mean().detach().cpu().item())


class MetricEvaluator:
    def __init__(self, device: torch.device, compute_lpips: bool = True) -> None:
        self.device = device
        self._lpips_metric = LPIPSMetric(device=device) if compute_lpips else None

    def evaluate(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
        metrics = {
            "psnr": compute_psnr(prediction, target),
            "ssim": compute_ssim(prediction, target),
            "lpips": float("nan"),
        }
        if self._lpips_metric is not None:
            metrics["lpips"] = self._lpips_metric(prediction, target)
        return metrics

    @staticmethod
    def summarize(records: list[dict[str, Any]]) -> dict[str, float]:
        if not records:
            raise ValueError("No metric records were provided.")
        summary: dict[str, float] = {}
        for key in ("runtime_ms", "psnr", "ssim", "lpips"):
            values = [float(record[key]) for record in records]
            summary[key] = float(np.mean(values))
        return summary
