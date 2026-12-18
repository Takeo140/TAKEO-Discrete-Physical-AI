"""
train.py - Physical Transformer 学習
python train.py --epochs 200 --d-model 256 --n-layer 4 --n-head 4
python train.py --text corpus.txt --epochs 100
フルサイズ例:
python train.py --d-model 1024 --n-layer 12 --n-head 16 --batch 16 --epochs 20 --text corpus.txt
"""
import argparse, pathlib, math, torch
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

def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+1+block_size] for i in ix])
    return x.to(device), y.to(device)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200, help="optimizer steps として扱う")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--text", type=str, default=None)
    ap.add_argument("--out", type=str, default="physical_transformer.pt")
    ap.add_argument("--tokenizer", type=str, default="tokenizer.json")
    ap.add_argument("--lambda-energy", type=float, default=0.01)
    ap.add_argument("--lambda-attn", type=float, default=0.001)
    args = ap.parse_args()

    corpus = pathlib.Path(args.text).read_text(encoding="utf-8") if args.text and pathlib.Path(args.text).exists() else DEFAULT_CORPUS * 40
    tok = CharTokenizer([corpus])
    data = torch.tensor(tok.encode(corpus), dtype=torch.long)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PhysicalTransformerConfig(
        vocab_size=tok.vocab_size, d_model=args.d_model, n_layer=args.n_layer,
        n_head=args.n_head, d_ff=4*args.d_model, max_len=max(args.block, 512),
        lambda_energy=args.lambda_energy, lambda_attn=args.lambda_attn,
    )
    model = PhysicalTransformer(cfg).to(device)
    print(f"device={device} vocab={tok.vocab_size} params={model.num_params()/1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    model.train()
    for step in range(args.epochs):
        x, y = get_batch(data, args.batch, args.block, device)
        logits, loss, info = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == args.epochs - 1:
            print(f"step {step:4d} loss={loss.item():.4f} ce={info['ce'].item():.4f} phys={info['physics'].item():.6f} entropy={info['attn_entropy'].item():.3f} energy={info['energy_mean'].item():.4f}")
    torch.save({"cfg": cfg.__dict__, "state_dict": model.state_dict()}, args.out)
    tok.save(args.tokenizer)
    print(f"saved -> {args.out}, {args.tokenizer}")
    # sample
    model.eval()
    prompt = torch.tensor([tok.encode("情報は", add_eos=False)], dtype=torch.long, device=device)
    out = model.generate(prompt, max_new_tokens=60, temperature=0.9)
    print("sample:", tok.decode(out[0].tolist()))

if __name__ == "__main__":
    main()
