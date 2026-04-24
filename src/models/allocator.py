from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from src.utils.io import load_json, save_json


def surrogate_quality(
    coordinates: tuple[np.ndarray, np.ndarray],
    q_inf: float,
    a_r: float,
    b_r: float,
    a_d: float,
    b_d: float,
) -> np.ndarray:
    k_r, k_d = coordinates
    return q_inf - a_r * np.exp(-b_r * k_r) - a_d * np.exp(-b_d * k_d)


@dataclass
class AllocatorParameters:
    metric_name: str
    q_inf: float
    a_r: float
    b_r: float
    a_d: float
    b_d: float
    pilot_method: str = "grid"
    budgets: list[int] = field(default_factory=list)
    source_csv: Optional[str] = None
    fitted_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    empirical_best: dict[str, dict[str, float]] = field(default_factory=dict)
    allocator_choices: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "AllocatorParameters":
        return cls(**data)


class StageAllocator:
    def __init__(self, parameters: AllocatorParameters) -> None:
        self.parameters = parameters

    @staticmethod
    def fit_from_dataframe(
        results: pd.DataFrame,
        metric_name: str = "psnr",
        pilot_method: str = "grid",
        budgets: Optional[Iterable[int]] = None,
        source_csv: Optional[str] = None,
    ) -> "StageAllocator":
        if metric_name not in results.columns:
            raise ValueError(f"Metric `{metric_name}` not found in results CSV.")

        filtered = results[results["method"] == pilot_method].copy()
        if filtered.empty:
            raise ValueError(f"No rows found for pilot method `{pilot_method}`.")
        if budgets is not None:
            budgets = list(budgets)
            filtered = filtered[filtered["B"].isin(budgets)]
        if filtered.empty:
            raise ValueError("No rows remain after budget filtering.")

        collapsed = (
            filtered.groupby(["B", "K_r", "K_d"], dropna=False)[metric_name]
            .mean()
            .reset_index()
            .sort_values(["B", "K_r", "K_d"])
        )
        if len(collapsed) < 5:
            raise ValueError("Need at least five pilot grid points to fit the allocator.")

        xdata = (
            collapsed["K_r"].to_numpy(dtype=np.float64),
            collapsed["K_d"].to_numpy(dtype=np.float64),
        )
        ydata = collapsed[metric_name].to_numpy(dtype=np.float64)

        max_quality = float(ydata.max())
        p0 = np.array([max_quality + 1.0, 1.0, 0.35, 1.0, 0.35], dtype=np.float64)
        bounds = (
            np.array([max_quality, 0.0, 1e-4, 0.0, 1e-4], dtype=np.float64),
            np.array([max_quality + 20.0, 100.0, 5.0, 100.0, 5.0], dtype=np.float64),
        )
        fitted, _ = curve_fit(
            surrogate_quality,
            xdata,
            ydata,
            p0=p0,
            bounds=bounds,
            maxfev=100000,
        )

        parameters = AllocatorParameters(
            metric_name=metric_name,
            q_inf=float(fitted[0]),
            a_r=float(fitted[1]),
            b_r=float(fitted[2]),
            a_d=float(fitted[3]),
            b_d=float(fitted[4]),
            pilot_method=pilot_method,
            budgets=sorted(int(value) for value in collapsed["B"].unique().tolist()),
            source_csv=source_csv,
        )

        allocator = StageAllocator(parameters)
        for budget in parameters.budgets:
            budget_rows = collapsed[collapsed["B"] == budget].sort_values(metric_name, ascending=False)
            best_row = budget_rows.iloc[0]
            parameters.empirical_best[str(budget)] = {
                "K_r": int(best_row["K_r"]),
                "K_d": int(best_row["K_d"]),
                metric_name: float(best_row[metric_name]),
            }
            parameters.allocator_choices[str(budget)] = allocator.allocate_budget(budget)
        return allocator

    @classmethod
    def load(cls, path: Union[str, Path]) -> "StageAllocator":
        return cls(AllocatorParameters.from_dict(load_json(path)))

    def save(self, path: Union[str, Path]) -> None:
        save_json(self.parameters.to_dict(), path)

    def predict_quality(self, k_r: Union[int, float], k_d: Union[int, float]) -> float:
        params = self.parameters
        value = surrogate_quality(
            (np.asarray([float(k_r)]), np.asarray([float(k_d)])),
            params.q_inf,
            params.a_r,
            params.b_r,
            params.a_d,
            params.b_d,
        )[0]
        return float(value)

    def _continuous_solution(self, budget: int) -> tuple[float, float]:
        params = self.parameters
        numerator = math.log((params.a_r * params.b_r) / (params.a_d * params.b_d)) + params.b_d * budget
        denominator = params.b_r + params.b_d
        k_r = numerator / denominator
        k_r = min(max(k_r, 0.0), float(budget))
        k_d = float(budget) - k_r
        return k_r, k_d

    def allocate_budget(self, budget: int) -> dict[str, float]:
        k_r_cont, k_d_cont = self._continuous_solution(budget)
        candidates = [(k_r, budget - k_r) for k_r in range(budget + 1)]
        best_k_r, best_k_d = max(candidates, key=lambda pair: self.predict_quality(pair[0], pair[1]))
        return {
            "B": int(budget),
            "K_r": int(best_k_r),
            "K_d": int(best_k_d),
            "K_r_cont": float(k_r_cont),
            "K_d_cont": float(k_d_cont),
            "predicted_quality": float(self.predict_quality(best_k_r, best_k_d)),
        }
