# TAKEO Unified Physical AI

A small open-weight physical-state predictor combining the three forms in
Takeo Yamamoto's earlier AI seeds into one model:

1. **Discrete complex-valued algebra** (TAKEO Discrete Physical AI) —
   four real state coordinates packed into two complex values,
   complex-linear maps, gated complex recurrent scan.
2. **Quantum-discrete circuit form** (quantum_discrete / quantum_trained) —
   data re-uploading layers of learned phase rotations and fixed
   entangling pair-mixing, executed as ordinary complex linear algebra
   on classical hardware. Not a quantum computer; no quantum hardware.
3. **Physical Transformer** — causal multi-head attention over the state
   window (attention = interaction, residual stream = conserved path),
   with layer-energy and attention-entropy regularizers.

The readout predicts a correction to quadratic extrapolation. Inference
averages an ensemble of independently seeded members
(127,832 real parameters per member).

## Results

Held-out test identical to TAKEO Discrete Physical AI:
250 synthetic trajectories (pendulum, damped oscillator, projectile,
two-body orbit, Lorenz), seed 999, window 16, 36,000 windows.
See `metrics.json` for the full record.

| model | test RMSE |
|---|---|
| persistence | 0.0666 |
| linear extrapolation | 0.0221 |
| quadratic extrapolation | 0.0113 |
| TAKEO Discrete Physical AI (previous seed) | 0.0214 |
| **TAKEO Unified Physical AI (2-member ensemble)** | **0.00066** |

## Run

```bash
pip install torch numpy   # CUDA build of PyTorch for NVIDIA GPU use
python predict.py            # auto: single CUDA GPU if available, else CPU
python predict.py --device cpu
python train.py --epochs 8 --trajectories 1200 --members 2 --device auto
python benchmark.py --device auto   # batch-wise speed + GPU memory (JSON)
pytest tests/
```

## GPU support

- `--device auto` (default) switches automatically between CPU and a
  single NVIDIA CUDA GPU (`cuda:0`) for training and inference;
  `--device cpu` / `--device cuda` force a device. Requesting CUDA on a
  machine without it is an error, never a silent CPU fallback.
- FP32 is the baseline precision on both CPU and GPU (no autocast /
  half precision), so outputs are directly comparable.
- `tests/test_device.py` checks CPU vs GPU outputs match within FP32
  tolerance; it skips gracefully when no CUDA GPU is present.
- `benchmark.py` measures inference speed per batch size
  (default 1/8/32/128/512) and, on CUDA, GPU memory
  allocated/reserved/peak. Run it on an NVIDIA GPU machine
  (`python benchmark.py --device cuda --out benchmark.json`) for real
  GPU numbers; on CPU-only machines it reports CPU speed and
  `gpu_memory: null`.

## Limitations

Simulation-trained research prototype on five synthetic systems.
Synthetic one-step results do not establish real-world performance;
autoregressive rollout error still compounds (see rollout10 in
metrics.json), and no real sensor data, out-of-distribution test, or
comparison with large industrial physical-AI systems has been done.
Not a validated general physical-world model, robot controller, or
safety-certified system.

## License

Apache-2.0. Author: Takeo Yamamoto.

## Virtual GPU benchmark (estimate, not measured)

> **Virtual estimate only — not measured on real NVIDIA hardware.** CPU figures were measured; GPU figures are theoretical estimates assuming FP32 eager execution, inputs resident on GPU, and kernel-launch overhead dominating this tiny model (~27 MFLOP/sample). Run `python benchmark.py --device cuda` on a GPU machine for real numbers.

| Batch | RTX 4060-class est. samples/sec | RTX 4090-class est. samples/sec |
|---:|---:|---:|
| 1 | 100–330 | 110–330 |
| 8 | 730–2,300 | 800–2,300 |
| 32 | 2,500–8,000 | 2,900–8,000 |
| 128 | 7,100–21,000 | 9,100–26,000 |
| 512 | 15,000–43,000 | 23,000–64,000 |

Estimated GPU memory for inference: about 0.4–0.8 GiB total (weights ~1 MiB; CUDA context dominates).
