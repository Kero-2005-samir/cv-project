"""Single-thread CPU timing and GPU hardware metadata collection helpers."""

from __future__ import annotations

import gc
import os
import platform
import time
from typing import Any, Callable

import numpy as np


def bench_callable(fn: Callable, *args, warmups: int = 20, repeats: int = 120) -> dict[str, float | int]:
    """Benchmark callable execution time (ms) after warmups in clean memory state."""
    gc.collect()
    times = []
    for i in range(warmups + repeats):
        t0 = time.perf_counter()
        _ = fn(*args)
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmups:
            times.append(dt)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if repeats > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p10_ms": float(np.percentile(arr, 10)),
        "p90_ms": float(np.percentile(arr, 90)),
        "warmups": int(warmups),
        "repeats": int(repeats),
    }


def collect_hardware_profile(device_requested: str = "auto") -> dict[str, Any]:
    """Collect CPU and optional PyTorch/CUDA GPU specifications."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count() or 1,
        "device_requested": device_requested,
        "torch_version": None,
        "cuda_available": False,
        "gpu_name": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info
