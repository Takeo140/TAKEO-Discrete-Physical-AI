"""文字レベル・トークナイザー (依存なし)."""
import json
class CharTokenizer:
    def __init__(self, texts=None):
        self.special = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
        self.stoi = {t: i for i, t in enumerate(self.special)}
        self.itos = {i: t for t, i in self.stoi.items()}
        if texts:
            self.build(texts)
    def build(self, texts):
        chars = set()
        for t in texts:
            chars.update(list(t))
        for c in sorted(chars):
            if c not in self.stoi:
                idx = len(self.stoi)
                self.stoi[c] = idx
                self.itos[idx] = c
        return self
    @property
    def vocab_size(self): return len(self.stoi)
    @property
    def pad_id(self): return self.stoi["<PAD>"]
    @property
    def bos_id(self): return self.stoi["<BOS>"]
    @property
    def eos_id(self): return self.stoi["<EOS>"]
    @property
    def unk_id(self): return self.stoi["<UNK>"]
    def encode(self, text, add_bos=True, add_eos=True):
        ids = [self.stoi.get(c, self.unk_id) for c in text]
        if add_bos: ids = [self.bos_id] + ids
        if add_eos: ids = ids + [self.eos_id]
        return ids
    def decode(self, ids):
        return "".join(self.itos.get(int(i), "") for i in ids if self.itos.get(int(i), "") not in self.special)
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.stoi, f, ensure_ascii=False, indent=2)
    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            stoi = json.load(f)
        tok = cls()
        tok.stoi = stoi
        tok.itos = {int(v): k for k, v in stoi.items()}
        return tok
