# TAKEO Discrete Physical AI

Research prototype for physical-state prediction using **discrete complex-valued
linear algebra**, executed on ordinary classical hardware. This is not a quantum
computer and requires no quantum hardware.

## Architecture
Four real state coordinates `[s0,s1,s2,s3]` are packed into two complex values
`[s0+i*s1, s2+i*s3]`. A trainable complex recurrent cell processes the history,
then decodes a prediction for the next state. The system identity and analytic
equations are not model inputs.

## Included
- Complex-valued recurrent predictor with PyTorch autograd.
- Synthetic trajectory generation: pendulum, damped oscillator, projectile,
  two-body orbit, and Lorenz system.
- Windowed training, checkpointing, validation metrics, inference example.
- Unit tests and Apache-2.0 license.

## Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m takeo_physical_ai.train --epochs 12 --trajectories 300
python -m takeo_physical_ai.predict --checkpoint artifacts/physical_ai.pt
pytest
```
For a quick CPU test use `--epochs 1 --trajectories 30`.

## Included checkpoint\n\n`artifacts/physical_ai.pt` is a small smoke-trained starter checkpoint (one epoch\non 30 synthetic trajectories). It proves the training and inference path runs; it\nis not a benchmark-grade or production-ready weight set. Retrain with larger\ntrajectory counts and more epochs for experiments.\n\n## Limitations
A simulation-trained research prototype, not a validated general physical-world
model, autonomous robot, or safety-certified controller. Synthetic results do
not establish real-world performance. Deployment requires representative real
sensor data, unit/coordinate definitions, out-of-distribution tests, safety
constraints, and hardware-in-the-loop validation.

## License
Apache-2.0. See `LICENSE`.
