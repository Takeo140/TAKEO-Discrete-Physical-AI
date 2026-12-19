"""Batch-wise inference benchmark + GPU memory measurement.

Run on an NVIDIA GPU machine for real GPU numbers:
    python benchmark.py --device cuda
On a CPU-only machine --device auto benchmarks the CPU and reports
gpu_memory as null; it never fabricates GPU figures. FP32 throughout.
"""
import argparse
import json
import time

import torch

from predict import load_ensemble


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def gpu_memory(device):
    if device.type != "cuda":
        return None
    return {
        "allocated_mib": torch.cuda.memory_allocated(device) / 2**20,
        "reserved_mib": torch.cuda.memory_reserved(device) / 2**20,
        "max_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "device_name": torch.cuda.get_device_name(device),
    }


def benchmark(model, device, batch_sizes=(1, 8, 32, 128, 512),
              warmup=3, repeats=20, window=16):
    model.eval()
    rows = []
    for bs in batch_sizes:
        x = torch.randn(bs, window, 4, dtype=torch.float32, device=device)
        with torch.no_grad():
            for _ in range(warmup):
                model(x)
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(repeats):
                model(x)
            sync(device)
            elapsed = time.perf_counter() - t0
        rows.append({
            "batch_size": bs,
            "ms_per_batch": elapsed / repeats * 1000,
            "samples_per_second": bs * repeats / elapsed,
            "gpu_memory": gpu_memory(device),
        })
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="unified_weights.pt")
    ap.add_argument("--device", default="auto",
                    help="auto (single CUDA GPU if available, else CPU), cpu, or cuda")
    ap.add_argument("--batch-sizes", default="1,8,32,128,512")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    model, device = load_ensemble(args.weights, args.device)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    result = {
        "device": str(device),
        "dtype": "float32",
        "cuda_available": torch.cuda.is_available(),
        "rows": benchmark(model, device,
                          [int(b) for b in args.batch_sizes.split(",")],
                          args.warmup, args.repeats),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
