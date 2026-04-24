from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd
import torch

from src.data.lol_dataset import LOLPairDataset
from src.models.allocator import StageAllocator
from src.models.rddm_core import ResidualDiffusion, UnetRes
from src.models.stage_sampler import SamplerOutput, StageSampler
from src.utils.io import ensure_dir, load_yaml, resolve_path, save_json, save_tensor_image
from src.utils.logging import configure_logger
from src.utils.metrics import MetricEvaluator
from src.utils.seed import set_seed
from src.utils.timing import measure_runtime_ms


@dataclass
class RDDMModelConfig:
    checkpoint_path: Path
    image_size: int = 256
    dim: int = 64
    dim_mults: tuple[int, ...] = (1, 2, 4, 8)
    channels: int = 3
    timesteps: int = 1000
    num_unet: int = 1
    objective: str = "auto_res_noise"
    test_res_or_noise: str = "res_noise"
    alpha_res_to_0_or_1: float = 1.0
    sum_scale: float = 1.0
    condition: bool = True
    input_condition: bool = False
    input_condition_mask: bool = False


@dataclass
class InferenceConfig:
    sampler_mode: str
    baseline_sampling_timesteps: int = 5
    disable_stochastic_noise: bool = False
    compute_lpips: bool = True
    smoke_test: bool = False
    smoke_test_items: int = 2
    device: str = "cuda"
    allocator_json: Optional[Path] = None


class RDDMRestorationRunner:
    def __init__(
        self,
        model_config: RDDMModelConfig,
        inference_config: InferenceConfig,
        logger,
    ) -> None:
        self.model_config = model_config
        self.inference_config = inference_config
        self.logger = logger
        self.device = self._resolve_device(inference_config.device)
        self.diffusion = self._load_diffusion_model(model_config).to(self.device)
        self.diffusion.eval()
        self.sampler = StageSampler(
            diffusion=self.diffusion,
            disable_stochastic_noise=inference_config.disable_stochastic_noise,
        )
        metric_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        self.metric_evaluator = MetricEvaluator(
            device=metric_device,
            compute_lpips=inference_config.compute_lpips,
        )

    @staticmethod
    def _resolve_device(device_name: str) -> torch.device:
        if device_name == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is not None and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        if device_name == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(device_name)

    def _load_diffusion_model(self, config: RDDMModelConfig) -> ResidualDiffusion:
        if not config.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {config.checkpoint_path}. Place the pretrained RDDM checkpoint there first."
            )

        model = UnetRes(
            dim=config.dim,
            dim_mults=config.dim_mults,
            channels=config.channels,
            num_unet=config.num_unet,
            condition=config.condition,
            input_condition=config.input_condition,
            objective=config.objective,
            test_res_or_noise=config.test_res_or_noise,
        )
        diffusion = ResidualDiffusion(
            model,
            image_size=config.image_size,
            timesteps=config.timesteps,
            sampling_timesteps=self.inference_config.baseline_sampling_timesteps,
            objective=config.objective,
            condition=config.condition,
            sum_scale=config.sum_scale,
            input_condition=config.input_condition,
            input_condition_mask=config.input_condition_mask,
            test_res_or_noise=config.test_res_or_noise,
            alpha_res_to_0_or_1=config.alpha_res_to_0_or_1,
        )

        checkpoint = torch.load(config.checkpoint_path, map_location="cpu")
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        missing, unexpected = diffusion.load_state_dict(state_dict, strict=False)
        if missing:
            self.logger.warning("Missing state_dict keys during checkpoint load: %s", missing[:10])
        if unexpected:
            self.logger.warning("Unexpected state_dict keys during checkpoint load: %s", unexpected[:10])
        return diffusion

    @staticmethod
    def _crop_to_original(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return image[..., :height, :width]

    def _select_sampler(
        self,
        sampler_mode: str,
        low_image: torch.Tensor,
        budget_B: Optional[int],
        K_r: Optional[int],
        K_d: Optional[int],
        seed: int,
        allocator: Optional[StageAllocator],
    ) -> SamplerOutput:
        if sampler_mode == "baseline":
            budget = budget_B or self.inference_config.baseline_sampling_timesteps
            return self.sampler.sample_baseline(low_image=low_image, budget=budget, seed=seed)
        if sampler_mode == "grid":
            if K_r is None or K_d is None:
                raise ValueError("Grid mode requires explicit K_r and K_d.")
            return self.sampler.sample_with_split(low_image=low_image, K_r=K_r, K_d=K_d, seed=seed)
        if sampler_mode == "fista":
            if K_r is None or K_d is None:
                raise ValueError("FISTA mode requires explicit K_r and K_d.")
            return self.sampler.sample_fista(low_image=low_image, K_r=K_r, K_d=K_d, seed=seed)
        if sampler_mode == "allocator":
            if allocator is None:
                raise ValueError("Allocator mode requires a fitted allocator JSON.")
            if budget_B is None:
                raise ValueError("Allocator mode requires budget_B.")
            return self.sampler.sample_allocator(low_image=low_image, budget=budget_B, allocator_state=allocator, seed=seed)
        raise ValueError(f"Unknown sampler mode: {sampler_mode}")

    def run(
        self,
        dataset: LOLPairDataset,
        output_dir: Union[str, Path],
        sampler_mode: str,
        budget_B: Optional[int],
        K_r: Optional[int],
        K_d: Optional[int],
        seed: int,
        save_images: bool,
        allocator: Optional[StageAllocator],
    ) -> pd.DataFrame:
        output_root = ensure_dir(output_dir)
        image_dir = ensure_dir(output_root / "images")
        records: list[dict[str, Any]] = []

        for index in range(len(dataset)):
            sample = dataset[index]
            low = sample["low"].unsqueeze(0).to(self.device)
            high = sample["high"].unsqueeze(0).to(self.device)
            image_seed = seed + index

            output, runtime_ms = measure_runtime_ms(
                lambda: self._select_sampler(
                    sampler_mode=sampler_mode,
                    low_image=low,
                    budget_B=budget_B,
                    K_r=K_r,
                    K_d=K_d,
                    seed=image_seed,
                    allocator=allocator,
                ),
                device=self.device,
            )
            prediction = self._crop_to_original(
                output.image,
                int(sample["original_height"]),
                int(sample["original_width"]),
            )
            target = self._crop_to_original(
                high,
                int(sample["original_height"]),
                int(sample["original_width"]),
            )
            metrics = self.metric_evaluator.evaluate(prediction, target)

            if save_images:
                save_tensor_image(prediction, image_dir / str(sample["name"]))

            records.append(
                {
                    "method": sampler_mode,
                    "B": int((budget_B if budget_B is not None else self.inference_config.baseline_sampling_timesteps)),
                    "K_r": output.K_r if output.K_r is not None else K_r,
                    "K_d": output.K_d if output.K_d is not None else K_d,
                    "runtime_ms": float(runtime_ms),
                    "psnr": metrics["psnr"],
                    "ssim": metrics["ssim"],
                    "lpips": metrics["lpips"],
                    "image_name": str(sample["name"]),
                }
            )
            self.logger.info(
                "Processed %s | mode=%s | B=%s | K_r=%s | K_d=%s | PSNR=%.3f | SSIM=%.4f | LPIPS=%.4f | runtime_ms=%.2f",
                sample["name"],
                sampler_mode,
                budget_B,
                output.K_r if output.K_r is not None else K_r,
                output.K_d if output.K_d is not None else K_d,
                metrics["psnr"],
                metrics["ssim"],
                metrics["lpips"],
                runtime_ms,
            )

        dataframe = pd.DataFrame.from_records(records)
        dataframe.to_csv(output_root / "metrics_per_image.csv", index=False)
        summary = (
            dataframe[["runtime_ms", "psnr", "ssim", "lpips"]]
            .mean(numeric_only=True)
            .to_frame()
            .T.assign(method=sampler_mode, B=budget_B, K_r=K_r, K_d=K_d)
        )
        summary.to_csv(output_root / "metrics_summary.csv", index=False)
        return dataframe


def _load_configs(
    config_path: Optional[Union[str, Path]]
) -> tuple[dict[str, Any], RDDMModelConfig, InferenceConfig]:
    if config_path is None:
        config_path = Path("configs/lolv1_baseline.yaml")
    raw = load_yaml(config_path)
    model_section = raw.get("model", {})
    inference_section = raw.get("inference", {})
    paths_section = raw.get("paths", {})

    model_config = RDDMModelConfig(
        checkpoint_path=resolve_path(model_section.get("checkpoint_path"), base_dir=Path(config_path).parent) or Path(""),
        image_size=int(model_section.get("image_size", 256)),
        dim=int(model_section.get("dim", 64)),
        dim_mults=tuple(model_section.get("dim_mults", [1, 2, 4, 8])),
        channels=int(model_section.get("channels", 3)),
        timesteps=int(model_section.get("timesteps", 1000)),
        num_unet=int(model_section.get("num_unet", 1)),
        objective=str(model_section.get("objective", "auto_res_noise")),
        test_res_or_noise=str(model_section.get("test_res_or_noise", "res_noise")),
        alpha_res_to_0_or_1=float(model_section.get("alpha_res_to_0_or_1", 1.0)),
        sum_scale=float(model_section.get("sum_scale", 1.0)),
        condition=bool(model_section.get("condition", True)),
        input_condition=bool(model_section.get("input_condition", False)),
        input_condition_mask=bool(model_section.get("input_condition_mask", False)),
    )
    inference_config = InferenceConfig(
        sampler_mode=str(inference_section.get("sampler_mode", "baseline")),
        baseline_sampling_timesteps=int(inference_section.get("baseline_sampling_timesteps", 5)),
        disable_stochastic_noise=bool(inference_section.get("disable_stochastic_noise", False)),
        compute_lpips=not bool(inference_section.get("skip_lpips", False)),
        smoke_test=bool(inference_section.get("smoke_test", False)),
        smoke_test_items=int(inference_section.get("smoke_test_items", 2)),
        device=str(inference_section.get("device", "auto")),
        allocator_json=resolve_path(inference_section.get("allocator_json") or paths_section.get("allocator_json"), base_dir=Path(config_path).parent),
    )
    return raw, model_config, inference_config


def run_inference(
    input_dir: str,
    output_dir: str,
    sampler_mode: str,
    budget_B: Optional[int] = None,
    K_r: Optional[int] = None,
    K_d: Optional[int] = None,
    seed: int = 0,
    save_images: bool = True,
    config_path: Optional[Union[str, Path]] = None,
    gt_dir: Optional[str] = None,
    manifest_path: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    allocator_json: Optional[Union[str, Path]] = None,
    smoke_test: Optional[bool] = None,
    disable_stochastic_noise: Optional[bool] = None,
    device: Optional[str] = None,
    compute_lpips: Optional[bool] = None,
) -> pd.DataFrame:
    config_base = Path(config_path).parent if config_path is not None else Path.cwd() / "configs"
    raw_config, model_config, inference_config = _load_configs(config_path)
    if checkpoint_path is not None:
        model_config.checkpoint_path = resolve_path(checkpoint_path, base_dir=config_base) or model_config.checkpoint_path
    if allocator_json is not None:
        inference_config.allocator_json = resolve_path(allocator_json, base_dir=config_base)
    if smoke_test is not None:
        inference_config.smoke_test = smoke_test
    if disable_stochastic_noise is not None:
        inference_config.disable_stochastic_noise = disable_stochastic_noise
    if device is not None:
        inference_config.device = device
    if compute_lpips is not None:
        inference_config.compute_lpips = compute_lpips

    set_seed(seed)
    output_root = ensure_dir(output_dir)
    logger = configure_logger("rddm_inference", Path("outputs/logs"), f"{Path(output_dir).name}.log")
    resolved_input_dir = resolve_path(input_dir, base_dir=config_base) or Path(input_dir)
    resolved_gt_dir = resolve_path(gt_dir or raw_config.get("data", {}).get("high_dir"), base_dir=config_base)
    resolved_manifest = resolve_path(manifest_path or raw_config.get("data", {}).get("manifest_path"), base_dir=config_base)
    dataset = LOLPairDataset(
        low_dir=resolved_input_dir,
        high_dir=resolved_gt_dir,
        manifest_path=resolved_manifest,
        min_size=model_config.image_size,
        max_items=inference_config.smoke_test_items if inference_config.smoke_test else None,
    )
    runner = RDDMRestorationRunner(model_config=model_config, inference_config=inference_config, logger=logger)
    allocator = (
        StageAllocator.load(inference_config.allocator_json)
        if sampler_mode == "allocator" and inference_config.allocator_json is not None
        else None
    )

    dataframe = runner.run(
        dataset=dataset,
        output_dir=output_root,
        sampler_mode=sampler_mode,
        budget_B=budget_B,
        K_r=K_r,
        K_d=K_d,
        seed=seed,
        save_images=save_images,
        allocator=allocator,
    )
    save_json(
        {
            "sampler_mode": sampler_mode,
            "budget_B": budget_B,
            "K_r": K_r,
            "K_d": K_d,
            "seed": seed,
            "save_images": save_images,
            "config_path": str(config_path) if config_path is not None else "configs/lolv1_baseline.yaml",
        },
        output_root / "run_config.json",
    )
    return dataframe
