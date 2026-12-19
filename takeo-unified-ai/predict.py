"""Load the ensemble weights and predict the next physical state.

Device: --device auto (default) uses a single NVIDIA CUDA GPU when
available, otherwise CPU. FP32 is the baseline precision on both.
"""
import argparse
import numpy as np
import torch
from model import UnifiedPhysicalAI, Ensemble, resolve_device, ensure_fp32
from physics import make_dataset


def load_ensemble(path='unified_weights.pt', device='auto'):
    device = resolve_device(device)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    members = []
    for sd in ckpt['state_dicts']:
        m = UnifiedPhysicalAI(**ckpt['config'])
        m.load_state_dict(sd)
        ensure_fp32(m).to(device).eval()
        members.append(m)
    return Ensemble(members).to(device).eval(), device


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='unified_weights.pt')
    ap.add_argument('--device', default='auto',
                    help='auto (CUDA if available, else CPU), cpu, or cuda')
    args = ap.parse_args()
    model, device = load_ensemble(args.weights, args.device)
    print(f'device: {device}')
    data = make_dataset(5, 160, seed=999)
    seq = torch.tensor(data[:, :16], dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = model(seq).cpu().numpy()
    print('predicted next state:\n', np.round(pred, 4))
    print('actual next state:\n', np.round(data[:, 16], 4))
