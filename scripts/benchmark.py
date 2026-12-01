"""Benchmark parameter counts (optical vs. electronic), GFLOPs, and latency for all DRONE variants."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import VARIANTS, build_model, count_parameters  # noqa: E402


def measure_gflops(model: torch.nn.Module, x: torch.Tensor) -> Optional[float]:
    try:
        from fvcore.nn import FlopCountAnalysis

        flops = FlopCountAnalysis(model, x).total()
        return flops / 1e9
    except Exception:
        return None


@torch.no_grad()
def measure_latency_ms(
    model: torch.nn.Module,
    x: torch.Tensor,
    warmup: int = 10,
    repeat: int = 50,
) -> float:
    model.eval()
    for _ in range(warmup):
        _ = model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        _ = model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeat * 1000.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark DRONE variants.")
    parser.add_argument("--variants", nargs="*", choices=list(VARIANTS.keys()), default=list(VARIANTS.keys()))
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x = torch.randn(args.batch_size, 3, args.size, args.size, device=args.device)
    x_single = x[:1]

    header = f"{'Variant':<16} {'Total (M)':>10} {'Optical':>10} {'Electronic':>11} {'GFLOPs':>9} {'Latency (ms)':>13}"
    print(header)
    print("-" * len(header))

    for variant in args.variants:
        model = build_model(variant, num_layers=args.num_layers, size=args.size).to(args.device)
        model.eval()
        stats = count_parameters(model)
        gflops = measure_gflops(model, x_single)
        ms = measure_latency_ms(model, x)
        gflops_str = f"{gflops:.3f}" if gflops is not None else "N/A"
        print(
            f"{variant:<16} {stats['total'] / 1e6:>10.3f} {stats['optical']:>10,} "
            f"{stats['electronic']:>11,} {gflops_str:>9} {ms:>13.2f}"
        )


if __name__ == "__main__":
    main()
