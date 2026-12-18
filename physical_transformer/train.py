"""train.py - Physical Transformer 学習 (--epochs は optimizer steps)
python train.py --text corpus.txt --epochs 1500
末尾10%を検証用に切り分け、検証CE最良のチェックポイントと metrics.json を保存。
学習率ウォームアップ+コサイン減衰つき。"""
import argparse, pathlib, math, json, time, torch
from physical_transformer.tokenizer import CharTokenizer
from physical_transformer.model import PhysicalTransformer, PhysicalTransformerConfig

DEFAULT_CORPUS = """
情報は物理である。文法は物理法則である。
言語は情報の流れであり、文法はその流れを支配する保存則である。
エネルギーが保存されるように、意味は文の中で保存される。
Attentionは粒子間の相互作用である。トークンは粒子であり、文脈は力の場である。
残差ストリームは運動量の保存経路であり、層は時間発展である。
エントロピーが増えるように、物語は拡散し、やがて収束する。
"""

def get_batch(data, batch_size, block_size, device, generator=None):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+1+block_size] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def evaluate(model, data, batch_size, block_size, device, batches=40, seed=123):
    model.eval(); g = torch.Generator().manual_seed(seed); total = n = 0
    for _ in range(batches):
        x, y = get_batch(data, batch_size, block_size, device, g)
        _, _, info = model(x, y)
        total += info['ce'].item() * len(x); n += len(x)
    model.train(); ce = total / n
    return ce, math.exp(ce)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--text", type=str, default=None)
    ap.add_argument("--repeat-default", type=int, default=0)
    ap.add_argument("--out", type=str, default="physical_transformer.pt")
    ap.add_argument("--tokenizer", type=str, default="tokenizer.json")
    ap.add_argument("--metrics", type=str, default="metrics.json")
    ap.add_argument("--lambda-energy", type=float, default=0.01)
    ap.add_argument("--lambda-attn", type=float, default=0.001)
    ap.add_argument("--eval-every", type=int, default=200)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    if args.text and pathlib.Path(args.text).exists():
        corpus = pathlib.Path(args.text).read_text(encoding="utf-8")
        corpus = DEFAULT_CORPUS * args.repeat_default + corpus
    else:
        corpus = DEFAULT_CORPUS * 40
    tok = CharTokenizer([corpus])
    data = torch.tensor(tok.encode(corpus), dtype=torch.long)
    split = int(0.9 * len(data)); train_data, val_data = data[:split], data[split:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PhysicalTransformerConfig(
        vocab_size=tok.vocab_size, d_model=args.d_model, n_layer=args.n_layer,
        n_head=args.n_head, d_ff=4*args.d_model, max_len=max(args.block, 512),
        dropout=args.dropout, lambda_energy=args.lambda_energy,
        lambda_attn=args.lambda_attn)
    model = PhysicalTransformer(cfg).to(device)
    print(f"device={device} vocab={tok.vocab_size} params={model.num_params()/1e6:.2f}M "
          f"train_tokens={len(train_data)} val_tokens={len(val_data)}", flush=True)
    init_ce, init_ppl = evaluate(model, val_data, args.batch, args.block, device)
    print(f"init val_ce={init_ce:.4f} val_ppl={init_ppl:.2f}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay, betas=(0.9, 0.95))
    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        t = (step - args.warmup) / max(1, args.epochs - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))
    model.train(); best_ce, best_state, history = init_ce, None, []; t0 = time.time()
    for step in range(args.epochs):
        for gp in opt.param_groups: gp['lr'] = lr_at(step)
        x, y = get_batch(train_data, args.batch, args.block, device)
        _, loss, info = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 20 == 0 or step == args.epochs - 1:
            print(f"step {step:4d} loss={loss.item():.4f} ce={info['ce'].item():.4f} "
                  f"phys={info['physics'].item():.6f} entropy={info['attn_entropy'].item():.3f}", flush=True)
        if (step + 1) % args.eval_every == 0 or step == args.epochs - 1:
            ce, ppl = evaluate(model, val_data, args.batch, args.block, device)
            history.append({"step": step + 1, "val_ce": ce, "val_ppl": ppl})
            print(f"  eval step {step+1} val_ce={ce:.4f} val_ppl={ppl:.2f}", flush=True)
            if ce < best_ce:
                best_ce = ce
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None: model.load_state_dict(best_state)
    final_ce, final_ppl = evaluate(model, val_data, args.batch, args.block, device, batches=80)
    metrics = {"parameters": model.num_params(), "vocab_size": tok.vocab_size,
               "train_tokens": int(len(train_data)), "val_tokens": int(len(val_data)),
               "steps": args.epochs, "batch": args.batch, "block": args.block,
               "init_val_ce": init_ce, "init_val_ppl": init_ppl,
               "best_val_ce": final_ce, "best_val_ppl": final_ppl,
               "history": history, "train_seconds": round(time.time() - t0, 1),
               "config": cfg.__dict__}
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict(),
                "metrics": metrics}, args.out)
    tok.save(args.tokenizer)
    pathlib.Path(args.metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved -> {args.out}, {args.tokenizer}, {args.metrics}")
    print(f"best val_ce={final_ce:.4f} val_ppl={final_ppl:.2f} (init {init_ce:.4f}/{init_ppl:.2f})")
    model.eval()
    prompt_text = "The music" if "T" in tok.stoi else "情報は"
    prompt = torch.tensor([tok.encode(prompt_text, add_eos=False)], dtype=torch.long, device=device)
    print("sample:", tok.decode(model.generate(prompt, max_new_tokens=120, temperature=0.8)[0].tolist()))

if __name__ == "__main__":
    main()
