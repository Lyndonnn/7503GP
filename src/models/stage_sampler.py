from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

from src.models.allocator import StageAllocator
from src.models.fista_sampler import FISTADenoisingStage, FISTAState
from src.models.rddm_core import (
    ModelResPrediction,
    ResidualDiffusion,
    normalize_to_neg_one_to_one,
    unnormalize_to_zero_to_one,
)


@dataclass
class SamplerOutput:
    image: torch.Tensor
    trajectory: list[torch.Tensor] = field(default_factory=list)
    K_r: Optional[int] = None
    K_d: Optional[int] = None


class StageSampler:
    """Stage-aware sampler built on top of the upstream coupled RDDM sampler.

    Upstream RDDM exposes a single coupled DDIM-like update:
    `x <- x - residual_step - denoising_step + stochastic_term`.

    The public repo does not provide an official DRDD-style two-stage sampler, so
    this prototype factorizes that coupled update into two conceptual stages:
    stage_r: keep only the residual-oriented drift term.
    stage_d: keep only the denoising-oriented drift term.

    This is the closest practical approximation available from the public RDDM
    code path and is documented explicitly in the README.
    """

    def __init__(
        self,
        diffusion: ResidualDiffusion,
        disable_stochastic_noise: bool = False,
    ) -> None:
        self.diffusion = diffusion
        self.disable_stochastic_noise = disable_stochastic_noise

    def _make_generator(self, device: torch.device, seed: int) -> torch.Generator:
        if device.type == "cuda":
            generator = torch.Generator(device=device)
        else:
            generator = torch.Generator()
        generator.manual_seed(seed)
        return generator

    def _randn_like(self, tensor: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        return torch.randn(tensor.shape, generator=generator, device=tensor.device, dtype=tensor.dtype)

    def _time_pairs(self, budget: int) -> list[tuple[int, int]]:
        if budget <= 0:
            raise ValueError("Budget must be positive.")
        total_timesteps = self.diffusion.num_timesteps
        times = torch.linspace(-1, total_timesteps - 1, steps=budget + 1)
        ordered = list(reversed(times.int().tolist()))
        return list(zip(ordered[:-1], ordered[1:]))

    def _init_state(self, low_image: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        low_norm = normalize_to_neg_one_to_one(low_image)
        if self.disable_stochastic_noise:
            latent = low_norm.clone()
        else:
            latent = low_norm + math.sqrt(self.diffusion.sum_scale) * self._randn_like(low_norm, generator)
        return low_norm, latent

    def _predict(
        self,
        low_norm: torch.Tensor,
        latent: torch.Tensor,
        time_index: int,
        x_start: Optional[torch.Tensor],
    ) -> ModelResPrediction:
        time_cond = torch.full((latent.shape[0],), time_index, device=latent.device, dtype=torch.long)
        self_cond = x_start if self.diffusion.self_condition else None
        return self.diffusion.model_predictions(low_norm, latent, time_cond, 0, self_cond)

    def _coefficients(self, time_index: int, time_next: int, eta: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha_cumsum = self.diffusion.alphas_cumsum[time_index]
        alpha_cumsum_next = self.diffusion.alphas_cumsum[time_next]
        alpha = alpha_cumsum - alpha_cumsum_next

        betas2_cumsum = self.diffusion.betas2_cumsum[time_index]
        betas2_cumsum_next = self.diffusion.betas2_cumsum[time_next]
        betas2 = betas2_cumsum - betas2_cumsum_next
        betas_cumsum = self.diffusion.betas_cumsum[time_index]
        sigma2 = eta * (betas2 * betas2_cumsum_next / betas2_cumsum)
        denoise_coef = betas_cumsum - torch.sqrt((betas2_cumsum_next - sigma2).clamp_min(0.0))
        return alpha, denoise_coef, sigma2

    def _noise_term(
        self,
        latent: torch.Tensor,
        sigma2: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        if self.disable_stochastic_noise or float(sigma2) <= 0.0:
            return torch.zeros_like(latent)
        return torch.sqrt(sigma2) * self._randn_like(latent, generator)

    @staticmethod
    def _finalize(image: torch.Tensor) -> torch.Tensor:
        return unnormalize_to_zero_to_one(image).clamp(0.0, 1.0)

    @torch.no_grad()
    def sample_baseline(
        self,
        low_image: torch.Tensor,
        budget: int,
        seed: int = 0,
        return_trajectory: bool = False,
    ) -> SamplerOutput:
        generator = self._make_generator(low_image.device, seed)
        low_norm, latent = self._init_state(low_image, generator)
        trajectory = [self._finalize(latent)] if return_trajectory else []
        x_start = None

        for time_index, time_next in self._time_pairs(budget):
            preds = self._predict(low_norm, latent, time_index, x_start)
            x_start = preds.pred_x_start
            if time_next < 0:
                latent = x_start
            else:
                alpha, denoise_coef, sigma2 = self._coefficients(time_index, time_next)
                latent = (
                    latent
                    - alpha * preds.pred_res
                    - denoise_coef * preds.pred_noise
                    + self._noise_term(latent, sigma2, generator)
                )
            if return_trajectory:
                trajectory.append(self._finalize(latent))
        return SamplerOutput(image=self._finalize(latent), trajectory=trajectory)

    @torch.no_grad()
    def sample_with_split(
        self,
        low_image: torch.Tensor,
        K_r: int,
        K_d: int,
        seed: int = 0,
        return_trajectory: bool = False,
    ) -> SamplerOutput:
        if K_r < 0 or K_d < 0:
            raise ValueError("K_r and K_d must be non-negative.")
        budget = K_r + K_d
        if budget <= 0:
            raise ValueError("K_r + K_d must be positive.")

        generator = self._make_generator(low_image.device, seed)
        low_norm, latent = self._init_state(low_image, generator)
        trajectory = [self._finalize(latent)] if return_trajectory else []
        x_start = None

        for step_index, (time_index, time_next) in enumerate(self._time_pairs(budget)):
            preds = self._predict(low_norm, latent, time_index, x_start)
            x_start = preds.pred_x_start
            if time_next < 0:
                latent = x_start
            else:
                alpha, denoise_coef, sigma2 = self._coefficients(time_index, time_next)
                noise_term = self._noise_term(latent, sigma2, generator)
                if step_index < K_r:
                    latent = latent - alpha * preds.pred_res + noise_term
                else:
                    latent = latent - denoise_coef * preds.pred_noise + noise_term
            if return_trajectory:
                trajectory.append(self._finalize(latent))

        return SamplerOutput(image=self._finalize(latent), trajectory=trajectory, K_r=K_r, K_d=K_d)

    @torch.no_grad()
    def sample_fista(
        self,
        low_image: torch.Tensor,
        K_r: int,
        K_d: int,
        seed: int = 0,
        return_trajectory: bool = False,
    ) -> SamplerOutput:
        if K_r < 0 or K_d < 0:
            raise ValueError("K_r and K_d must be non-negative.")
        budget = K_r + K_d
        generator = self._make_generator(low_image.device, seed)
        low_norm, latent = self._init_state(low_image, generator)
        trajectory = [self._finalize(latent)] if return_trajectory else []
        x_start = None
        time_pairs = self._time_pairs(budget)

        for step_index, (time_index, time_next) in enumerate(time_pairs[:K_r]):
            preds = self._predict(low_norm, latent, time_index, x_start)
            x_start = preds.pred_x_start
            if time_next < 0:
                latent = x_start
            else:
                alpha, _, sigma2 = self._coefficients(time_index, time_next)
                latent = latent - alpha * preds.pred_res + self._noise_term(latent, sigma2, generator)
            if return_trajectory:
                trajectory.append(self._finalize(latent))

        if K_d == 0:
            return SamplerOutput(image=self._finalize(latent), trajectory=trajectory, K_r=K_r, K_d=K_d)

        state = FISTAState(y=latent.clone(), z=latent.clone(), s=1.0)
        for time_index, time_next in time_pairs[K_r:]:
            preds = self._predict(low_norm, state.y, time_index, x_start)
            x_start = preds.pred_x_start
            if time_next < 0:
                state = FISTAState(y=x_start, z=x_start, s=state.s)
            else:
                _, denoise_coef, sigma2 = self._coefficients(time_index, time_next)
                noise_term = self._noise_term(state.y, sigma2, generator)
                state = FISTADenoisingStage.step(
                    state=state,
                    drift=preds.pred_noise,
                    tau=denoise_coef,
                    stochastic_term=noise_term,
                )
            if return_trajectory:
                trajectory.append(self._finalize(state.z))

        return SamplerOutput(image=self._finalize(state.z), trajectory=trajectory, K_r=K_r, K_d=K_d)

    @torch.no_grad()
    def sample_allocator(
        self,
        low_image: torch.Tensor,
        budget: int,
        allocator_state: StageAllocator,
        seed: int = 0,
        return_trajectory: bool = False,
    ) -> SamplerOutput:
        allocation = allocator_state.allocate_budget(budget)
        return self.sample_fista(
            low_image=low_image,
            K_r=int(allocation["K_r"]),
            K_d=int(allocation["K_d"]),
            seed=seed,
            return_trajectory=return_trajectory,
        )
