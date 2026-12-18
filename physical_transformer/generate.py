"""python generate.py --prompt "情報は" --temp 0.9"""
import argparse, torch
from physical_transformer.tokenizer import CharTokenizer
from physical_transformer.model import PhysicalTransformer, PhysicalTransformerConfig
ap = argparse.ArgumentParser()
ap.add_argument("--prompt", type=str, default="情報は")
ap.add_argument("--temp", type=float, default=0.9)
ap.add_argument("--len", type=int, default=120)
ap.add_argument("--model", type=str, default="physical_transformer.pt")
ap.add_argument("--tokenizer", type=str, default="tokenizer.json")
args = ap.parse_args()
tok = CharTokenizer.load(args.tokenizer)
ckpt = torch.load(args.model, map_location="cpu")
cfg = PhysicalTransformerConfig(**ckpt["cfg"])
model = PhysicalTransformer(cfg)
model.load_state_dict(ckpt["state_dict"])
model.eval()
idx = torch.tensor([tok.encode(args.prompt, add_eos=False)], dtype=torch.long)
out = model.generate(idx, max_new_tokens=args.len, temperature=args.temp)
print(tok.decode(out[0].tolist()))
