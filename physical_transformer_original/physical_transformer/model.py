"""
model.py - Physical Transformer

標準Transformer (Decoder-only, GPT型) に物理対応を入れたもの.
形式自体はTransformer型. 物理は以下に入る:
1. 層方向エネルギー保存の正則化
2. Attentionエントロピーの正則化 (相互作用の散逸制御)
3. 残差ストリームを保存経路として扱い、エネルギーを監視可能にする
"""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from .physics import physics_loss, energy, attention_entropy

@dataclass
class PhysicalTransformerConfig:
    vocab_size: int = 256
    d_model: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_ff: int = 1024
    max_len: int = 512
    dropout: float = 0.1
    lambda_energy: float = 0.01
    lambda_attn: float = 0.001

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(cfg.max_len, cfg.max_len)).view(1, 1, cfg.max_len, cfg.max_len), persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        probs = F.softmax(att, dim=-1)
        probs_dropped = self.attn_drop(probs)
        y = probs_dropped @ v
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.resid_drop(self.proj(y))
        return y, probs

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.proj = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)
    def forward(self, x):
        a, probs = self.attn(self.ln1(x))
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, probs

class PhysicalTransformer(nn.Module):
    def __init__(self, cfg: PhysicalTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # weight tying: 入力埋め込みと出力射影を共有 (対称性)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.max_len
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        hidden_per_layer = [x]
        attn_list = []
        for block in self.blocks:
            x, probs = block(x)
            hidden_per_layer.append(x)
            attn_list.append(probs)
        x_norm = self.ln_f(x)
        logits = self.head(x_norm)
        loss = None
        info = {}
        if targets is not None:
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            phys, phys_info = physics_loss(
                hidden_per_layer, attn_list,
                lambda_e=self.cfg.lambda_energy,
                lambda_a=self.cfg.lambda_attn,
            )
            loss = ce + phys
            info = {
                "ce": ce.detach(),
                "physics": phys.detach(),
                "energy_mean": energy(x).mean().detach(),
                "attn_entropy": torch.stack([attention_entropy(a) for a in attn_list]).mean().detach() if attn_list else torch.tensor(0.0),
                **phys_info,
            }
        return logits, loss, info

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=120, temperature=0.9, top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_len:]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
