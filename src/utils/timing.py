from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional, Union

import torch


def synchronize_if_needed(device: Optional[Union[torch.device, str]]) -> None:
    if device is None:
        return
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(torch_device)


@dataclass
class RuntimeMeasurement:
    runtime_ms: float


@contextmanager
def timer(device: Optional[Union[torch.device, str]] = None) -> Iterator[RuntimeMeasurement]:
    measurement = RuntimeMeasurement(runtime_ms=0.0)
    synchronize_if_needed(device)
    start = time.perf_counter()
    try:
        yield measurement
    finally:
        synchronize_if_needed(device)
        measurement.runtime_ms = (time.perf_counter() - start) * 1000.0


def measure_runtime_ms(fn, device: Optional[Union[torch.device, str]] = None):
    synchronize_if_needed(device)
    start = time.perf_counter()
    result = fn()
    synchronize_if_needed(device)
    runtime_ms = (time.perf_counter() - start) * 1000.0
    return result, runtime_ms
