import copy

import pytest
import torch

from model import UnifiedPhysicalAI, resolve_device, ensure_fp32
from benchmark import benchmark, gpu_memory


def test_resolve_device_auto_and_cpu():
    assert resolve_device("cpu").type == "cpu"
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert resolve_device("auto").type == expected


def test_resolve_device_cuda_unavailable_raises():
    if torch.cuda.is_available():
        pytest.skip("CUDA available on this machine")
    with pytest.raises(RuntimeError):
        resolve_device("cuda")


def test_fp32_baseline():
    m = ensure_fp32(UnifiedPhysicalAI(d=32, layers=1, qlayers=1))
    assert all(p.dtype == torch.float32 for p in m.parameters())
    out = m(torch.randn(2, 16, 4, dtype=torch.float64))
    assert out.dtype == torch.float32


def test_cpu_gpu_output_match():
    if not torch.cuda.is_available():
        pytest.skip("no NVIDIA CUDA GPU on this machine")
    torch.manual_seed(0)
    cpu = ensure_fp32(UnifiedPhysicalAI(d=48, layers=3, qlayers=3)).eval()
    gpu = copy.deepcopy(cpu).to("cuda:0").eval()
    x = torch.randn(8, 16, 4, dtype=torch.float32)
    with torch.no_grad():
        y_cpu = cpu(x)
        y_gpu = gpu(x.to("cuda:0")).cpu()
    # FP32 on both; only floating-point reduction order may differ.
    assert torch.allclose(y_cpu, y_gpu, rtol=1e-4, atol=1e-5), \
        (y_cpu - y_gpu).abs().max().item()


def test_benchmark_smoke_cpu():
    m = ensure_fp32(UnifiedPhysicalAI(d=32, layers=1, qlayers=1)).eval()
    rows = benchmark(m, torch.device("cpu"), batch_sizes=(1, 4),
                     warmup=1, repeats=2)
    assert [r["batch_size"] for r in rows] == [1, 4]
    assert all(r["samples_per_second"] > 0 for r in rows)
    assert all(r["gpu_memory"] is None for r in rows)
    assert gpu_memory(torch.device("cpu")) is None
