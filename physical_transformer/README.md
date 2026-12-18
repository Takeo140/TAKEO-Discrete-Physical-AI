# Physical Transformer - 物理トランスフォーマー

情報を物理量、文法を物理法則として扱う Decoder-only Transformer (GPT型)。

## 対応付け
- トークン = 粒子、埋め込み = 初期位置
- Attention = 粒子間相互作用、注意重み = 結合
- 残差ストリーム = 運動量の保存経路
- 層方向 = 時間発展、各層エネルギー $E_l = \frac{1}{2}|h_l|^2$ の保存を正則化
- Attentionエントロピー = 相互作用の散逸

## 損失
`Loss = CrossEntropy + λ_e * Var(層エネルギー) + λ_a * Var(Attentionエントロピー)`

## 使い方
```bash
pip install -r requirements.txt
python example.py
python train.py --epochs 200 --d-model 256 --n-layer 4 --n-head 4
python generate.py --prompt "情報は" --temp 0.9
```

## フルサイズ例
```bash
python train.py --text corpus.txt --d-model 1024 --n-layer 12 --n-head 16 --batch 16 --block 1024 --epochs 10000
```
d_model=1024, 12層で約1.2億パラメータ級。GPU必須。

## 構成
```
physical_transformer/
  model.py     - PhysicalTransformer
  physics.py   - エネルギー保存 / Attentionエントロピー
  tokenizer.py - 文字トークナイザー
train.py / generate.py / example.py
```

## ライセンス
Apache 2.0 - Author: Takeo Yamamoto

## Included checkpoint (2026-12-18)

`physical_transformer.pt` + `tokenizer.json` + `metrics.json`: 1,342,720 parameters,
d_model=160, 4 layers, 4 heads, block=96, vocab=162. Trained 700 steps
(batch 16) on the author's English corpus (2.67M chars) plus the default
Japanese corpus repeated 300x; last 10% held out for validation.
Validation cross-entropy 5.122 -> 2.117, perplexity 167.7 -> 8.31
(untrained -> trained, same held-out split). Character-level output is
still rough; this is a small seed, not a fluent language model.
Training now uses a validation split, warmup + cosine LR, and
best-checkpoint saving (see `train.py`).
