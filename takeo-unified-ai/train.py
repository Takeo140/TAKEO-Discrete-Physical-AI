"""Train + honestly evaluate TAKEO Unified Physical AI.

Same five synthetic systems and same held-out protocol as
TAKEO Discrete Physical AI (250 trajectories, seed 999, window 16),
so numbers are directly comparable with the earlier seed
(RMSE 0.0214) and with persistence / linear / quadratic baselines.
"""
import argparse, json, math, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from physics import make_dataset
from model import (UnifiedPhysicalAI, Ensemble, count_parameters,
                   resolve_device, ensure_fp32)

torch.set_num_threads(4)
WINDOW = 16


def windows(data, stride=1):
    x = np.stack([data[:, t - WINDOW:t] for t in range(WINDOW, data.shape[1], stride)], 1)
    y = data[:, WINDOW::stride]
    return (torch.tensor(x.reshape(-1, WINDOW, 4), dtype=torch.float32),
            torch.tensor(y.reshape(-1, 4), dtype=torch.float32))


def evaluate(model, x, y, bs=1024):
    model.eval(); se = 0.0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            se += F.mse_loss(model(x[i:i+bs]), y[i:i+bs], reduction='sum').item()
    mse = se / y.numel()
    return mse, math.sqrt(mse)


def rollout_rmse(model, data, horizon=10):
    """Autoregressive rollout from the first window of each trajectory."""
    model.eval()
    device = next(model.parameters()).device
    seq = torch.tensor(data[:, :WINDOW].copy(), dtype=torch.float32, device=device)
    preds = []
    with torch.no_grad():
        for _ in range(horizon):
            p = model(seq)
            preds.append(p.cpu().numpy())
            seq = torch.cat((seq[:, 1:], p.unsqueeze(1)), 1)
    pred = np.stack(preds, 1)
    true = data[:, WINDOW:WINDOW + horizon]
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def train_one(seed, epochs, x_tr, y_tr, x_va, y_va, device):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    model = ensure_fp32(UnifiedPhysicalAI(d=48, layers=3, qlayers=3)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    n = len(x_tr); bs = 512
    steps = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    best, best_state = 1e9, None
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            pred, reg = model(x_tr[idx], return_reg=True)
            loss = F.mse_loss(pred, y_tr[idx]) + 1e-4 * reg
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        _, va = evaluate(model, x_va, y_va)
        if va < best:
            best = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"seed {seed} epoch {ep+1}/{epochs} val_rmse {va:.5f} best {best:.5f}", flush=True)
    model.load_state_dict(best_state)
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--trajectories', type=int, default=2000)
    ap.add_argument('--members', type=int, default=3)
    ap.add_argument('--device', default='auto',
                    help='auto (single CUDA GPU if available, else CPU), cpu, or cuda')
    args = ap.parse_args()
    device = resolve_device(args.device)
    print(f'device: {device} dtype: float32')
    t0 = time.time()
    train_data = make_dataset(args.trajectories, 160, seed=7)
    val_data = make_dataset(250, 160, seed=1234)
    test_data = make_dataset(250, 160, seed=999)   # same held-out set as TAKEO seed
    x_tr, y_tr = windows(train_data, stride=2)
    x_va, y_va = windows(val_data)
    x_te, y_te = windows(test_data)
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_va, y_va = x_va.to(device), y_va.to(device)
    x_te, y_te = x_te.to(device), y_te.to(device)
    print(f"train windows {len(x_tr)} test windows {len(x_te)}")

    members, member_metrics = [], []
    for seed in range(args.members):
        m, best_va = train_one(seed, args.epochs, x_tr, y_tr, x_va, y_va, device)
        mse, rmse = evaluate(m, x_te, y_te)
        member_metrics.append(dict(seed=seed, val_rmse=best_va,
                                   test_mse=mse, test_rmse=rmse,
                                   rollout10_rmse=rollout_rmse(m, test_data)))
        members.append(m)
        print(member_metrics[-1], flush=True)
        torch.save(dict(state_dicts=[{k: v.detach().cpu() for k, v in mm.state_dict().items()} for mm in members],
                        config=dict(d=48, layers=3, qlayers=3, heads=4)),
                   'unified_weights.pt')

    ens = Ensemble(members)
    ens_mse, ens_rmse = evaluate(ens, x_te, y_te)

    last, prev, prev2 = x_te[:, -1], x_te[:, -2], x_te[:, -3]
    baselines = {}
    for name, p in [('persistence', last),
                    ('linear_extrapolation', last + (last - prev)),
                    ('quadratic_extrapolation', last + (last - prev) + ((last - prev) - (prev - prev2)))]:
        mse = F.mse_loss(p, y_te).item()
        baselines[name] = dict(mse=mse, rmse=math.sqrt(mse))

    metrics = dict(
        model="TAKEO Unified Physical AI (complex + quantum-discrete re-uploading + physical transformer + gated complex scan)",
        parameters_per_member=count_parameters(members[0]),
        members=args.members,
        train_trajectories=args.trajectories, epochs=args.epochs,
        test="250 trajectories, seed 999, window 16, 36000 windows (same as TAKEO Discrete Physical AI)",
        member_metrics=member_metrics,
        ensemble=dict(test_mse=ens_mse, test_rmse=ens_rmse,
                      rollout10_rmse=rollout_rmse(ens, test_data)),
        baselines=baselines,
        previous_seed_rmse=0.0214,
        device=str(device), dtype='float32',
        train_seconds=round(time.time() - t0, 1),
    )
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    torch.save(dict(state_dicts=[{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in members],
                    config=dict(d=48, layers=3, qlayers=3, heads=4)),
               'unified_weights.pt')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
