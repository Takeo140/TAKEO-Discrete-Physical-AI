"""Load the ensemble weights and predict the next physical state."""
import argparse
import numpy as np
import torch
from model import UnifiedPhysicalAI, Ensemble
from physics import make_dataset


def load_ensemble(path='unified_weights.pt'):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    members = []
    for sd in ckpt['state_dicts']:
        m = UnifiedPhysicalAI(**ckpt['config'])
        m.load_state_dict(sd)
        m.eval()
        members.append(m)
    return Ensemble(members)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='unified_weights.pt')
    args = ap.parse_args()
    model = load_ensemble(args.weights)
    data = make_dataset(5, 160, seed=999)
    seq = torch.tensor(data[:, :16])
    with torch.no_grad():
        pred = model(seq).numpy()
    print('predicted next state:\n', np.round(pred, 4))
    print('actual next state:\n', np.round(data[:, 16], 4))
