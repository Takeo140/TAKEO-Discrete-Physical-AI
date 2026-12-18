"""python example.py - 学習前の動作確認"""
import torch
from physical_transformer.tokenizer import CharTokenizer
from physical_transformer.model import PhysicalTransformer, PhysicalTransformerConfig
corpus = "情報は物理である。文法は物理法則である。" * 20
tok = CharTokenizer([corpus])
cfg = PhysicalTransformerConfig(vocab_size=tok.vocab_size, d_model=128, n_layer=2, n_head=4, d_ff=512)
model = PhysicalTransformer(cfg)
print(f"params={model.num_params()/1e6:.2f}M vocab={tok.vocab_size}")
ids = torch.tensor([tok.encode(corpus)[:64]])
logits, loss, info = model(ids[:, :-1], ids[:, 1:])
print("loss", loss.item(), {k: float(v) for k, v in info.items()})
out = model.generate(torch.tensor([tok.encode("情報は", add_eos=False)]), max_new_tokens=40)
print(tok.decode(out[0].tolist()))
