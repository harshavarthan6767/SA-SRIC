"""Benchmark model inference time."""
from __future__ import annotations

import time
from typing import Optional

import torch


def benchmark_inference(
    model: torch.nn.Module,
    input_shape: tuple = (1, 1, 256, 256),
    device: str = "cuda",
    warmup_runs: int = 5,
    benchmark_runs: int = 50,
) -> dict[str, float]:
    """Benchmark model inference time.

    Returns dict with keys: avg_ms, std_ms, min_ms, max_ms.
    """
    device = torch.device(device)
    model = model.to(device).eval()
    x = torch.randn(*input_shape, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(x)

    # Sync before timing (GPU)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)  # ms

    import numpy as np
    times_arr = np.array(times)
    return {
        "avg_ms": float(times_arr.mean()),
        "std_ms": float(times_arr.std()),
        "min_ms": float(times_arr.min()),
        "max_ms": float(times_arr.max()),
    }


if __name__ == "__main__":
    from src.models.unet import UNetIR2RGB

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNetIR2RGB(in_channels=1, out_channels=3, base=64)
    print(f"Benchmarking U-Net on {device}...")
    results = benchmark_inference(model, device=device, warmup_runs=3, benchmark_runs=20)
    print(f"  Avg: {results['avg_ms']:.2f} ms")
    print(f"  Std: {results['std_ms']:.2f} ms")
    print(f"  Min: {results['min_ms']:.2f} ms")
    print(f"  Max: {results['max_ms']:.2f} ms")
