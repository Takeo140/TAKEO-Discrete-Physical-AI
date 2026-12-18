"""
physics.py - Transformerにおける物理の対応

- トークン = 粒子, 埋め込み = 初期位置
- Attention = 粒子間相互作用 (力). 注意重み = 結合定数
- 残差ストリーム = 運動量の保存経路
- 層方向の発展 = 時間発展. 各層の隠れ状態エネルギー E_l = 1/2 |h_l|^2
- LayerNorm = エネルギー殻への射影
- Attentionエントロピー = 相互作用の散逸 / 集中度
"""
import torch
import torch.nn.functional as F

def energy(hidden):
    """hidden: [..., D] -> [... ]  E = 1/2 |h|^2 / D (次元で正規化)"""
    return 0.5 * torch.mean(hidden ** 2, dim=-1)

def layer_energy_conservation(hidden_per_layer):
    """
    hidden_per_layer: list of [B, T, D]
    層を時間とみなし、平均エネルギーの層間ばらつきを罰する.
    """
    if len(hidden_per_layer) < 2:
        return torch.tensor(0.0, device=hidden_per_layer[0].device)
    energies = torch.stack([energy(h).mean() for h in hidden_per_layer])
    return torch.var(energies)

def attention_entropy(attn_probs, eps=1e-9):
    """attn_probs: [B, H, T, T] -> 平均エントロピー"""
    p = attn_probs.clamp_min(eps)
    return -(p * torch.log(p)).sum(dim=-1).mean()

def attention_entropy_loss(attn_probs_list, target=None):
    """
    注意が一点に潰れる (エントロピー0) のも、完全一様になるのも防ぐ.
    target が None の場合はエントロピーの分散だけを抑える.
    """
    if not attn_probs_list:
        return torch.tensor(0.0)
    ents = torch.stack([attention_entropy(a) for a in attn_probs_list])
    if target is None:
        return torch.var(ents)
    return torch.mean((ents - target) ** 2)

def physics_loss(hidden_per_layer, attn_probs_list, lambda_e=0.01, lambda_a=0.001):
    e_loss = layer_energy_conservation(hidden_per_layer)
    a_loss = attention_entropy_loss(attn_probs_list)
    total = lambda_e * e_loss + lambda_a * a_loss
    return total, {"energy_var": e_loss.detach(), "attn_entropy_var": a_loss.detach()}
