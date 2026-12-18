# TAKEO Discrete Physical AI

Research prototype for physical-state prediction using **discrete complex-valued
linear algebra**, executed on ordinary classical hardware. This is not a quantum
computer and requires no quantum hardware.

## Architecture
Four real state coordinates `[s0,s1,s2,s3]` are packed into two complex values
`[s0+i*s1, s2+i*s3]`. A trainable complex recurrent cell processes the history,
then decodes a correction to linear extrapolation of the last step. The system identity and analytic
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
python -m takeo_physical_ai.train
python -m takeo_physical_ai.predict --checkpoint artifacts/physical_ai.pt
pytest
```
For a quick CPU test use `--epochs 1 --trajectories 30`.

## Included checkpoint

`artifacts/physical_ai.pt` (v2) is trained on 1,600 synthetic trajectories
(8 epochs, hidden size 64, 40,518 parameters; gated complex cell with
first- and second-difference inputs, update/reset gates, a real MLP readout,
and a residual correction to linear extrapolation).
Best validation MSE: 0.0000646.  On a held-out set (250 trajectories,
seed 999, 36,000 windows): MSE 0.000103 / RMSE 0.0102, versus
persistence MSE 0.004434 and linear extrapolation MSE 0.000486.
The v1 checkpoint scored MSE 0.000458 / RMSE 0.0214 on the same held-out set,
and the original smoke checkpoint scored MSE 3.115.

## Limitations
A simulation-trained research prototype, not a validated general physical-world
model, autonomous robot, or safety-certified controller. Synthetic results do
not establish real-world performance. Deployment requires representative real
sensor data, unit/coordinate definitions, out-of-distribution tests, safety
constraints, and hardware-in-the-loop validation.

## License
Apache-2.0. See `LICENSE`.
