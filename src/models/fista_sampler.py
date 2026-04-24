from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import torch


@dataclass
class FISTAState:
    y: torch.Tensor
    z: torch.Tensor
    s: float = 1.0


class FISTADenoisingStage:
    """FISTA-style accelerator used only for the denoising stage."""

    @staticmethod
    def step(
        state: FISTAState,
        drift: torch.Tensor,
        tau: Union[torch.Tensor, float],
        stochastic_term: Union[torch.Tensor, float],
    ) -> FISTAState:
        tau_tensor = tau if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), device=state.y.device)
        z_prev = state.y - tau_tensor * drift
        if isinstance(stochastic_term, torch.Tensor):
            z_prev = z_prev + stochastic_term
        else:
            z_prev = z_prev + float(stochastic_term)
        s_prev = float((1.0 + (1.0 + 4.0 * state.s * state.s) ** 0.5) / 2.0)
        momentum = (state.s - 1.0) / s_prev
        y_prev = z_prev + momentum * (z_prev - state.z)
        return FISTAState(y=y_prev, z=z_prev, s=s_prev)
