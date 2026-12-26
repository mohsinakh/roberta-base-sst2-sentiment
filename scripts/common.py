"""Shared by train.py, distill.py and evaluate.py."""
import re
import random

import numpy as np
import torch

NAMES = ["negative", "neutral", "positive"]
PUBLIC_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
PRETRAINED = "cardiffnlp/twitter-roberta-large-2022-154m"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
AMP = torch.float16 if DEVICE == "cuda" else torch.bfloat16


def seed(n: int = 42) -> None:
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)


def encode(tok, texts, limit: int) -> list[list[int]]:
    """Token ids. A long text keeps its first third and last two thirds of the limit: reviews often end with the verdict."""
    ids = tok(list(texts))["input_ids"]
    return [x if len(x) <= limit else x[:limit // 3] + x[-(limit - limit // 3):] for x in ids]


def collate(rows, pad: int = 1) -> dict:
    m = max(map(len, rows))
    x = torch.tensor([r + [pad] * (m - len(r)) for r in rows])
    return dict(input_ids=x.to(DEVICE), attention_mask=(x != pad).long().to(DEVICE))


def batches(X, size: int) -> list[list[int]]:
    """Random batches of texts of about the same length, so little time goes into padding."""
    i, out = list(range(len(X))), []
    random.shuffle(i)
    for k in range(0, len(i), size * 50):
        c = sorted(i[k:k + size * 50], key=lambda j: len(X[j]))
        out += [c[a:a + size] for a in range(0, len(c), size)]
    random.shuffle(out)
    return out


def layer_groups(model, lr: float, decay: float = 0.95) -> list[dict]:
    """Earlier layers get a lower learning rate."""
    n, groups = model.config.num_hidden_layers, []
    for name, p in model.named_parameters():
        hit = re.search(r"layer\.(\d+)\.", name)
        depth = 0 if "classifier" in name else n - int(hit[1]) if hit else n + 1
        rate = lr * decay ** depth
        groups.append(dict(params=[p], lr=rate, base=rate, weight_decay=0.0 if p.ndim == 1 else 0.01))
    return groups


class Average:
    """A running average of the weights, which becomes the final model."""
    def __init__(self, model):
        self.params, self.mean = list(model.parameters()), [p.detach().clone() for p in model.parameters()]

    @torch.no_grad()
    def update(self, step: int) -> None:
        torch._foreach_lerp_(self.mean, self.params, 1 - min(0.999, (step + 1) / (step + 10)))

    @torch.no_grad()
    def apply(self) -> None:
        for p, m in zip(self.params, self.mean):
            p.copy_(m)


def probabilities(tok, model, texts, limit: int = 256, size: int = 32) -> np.ndarray:
    """Columns negative, neutral, positive. A two-way model gets zero for neutral."""
    ids = encode(tok, texts, limit)
    order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
    out = np.zeros((len(ids), model.config.num_labels), "float32")
    model.eval()
    for k in range(0, len(order), size):
        b = order[k:k + size]
        with torch.no_grad():
            out[b] = model(**collate([ids[j] for j in b])).logits.float().softmax(-1).cpu().numpy()
    return out if out.shape[1] == 3 else np.stack([out[:, 0], np.zeros(len(out)), out[:, 1]], 1)


def macro_f1(y, h) -> float:
    return float(np.mean([2 * ((h == c) & (y == c)).sum() / max(1, (h == c).sum() + (y == c).sum()) for c in sorted(set(y))]) * 100)


def score(data, p, split: str) -> dict:
    """Per source. pos_neg: right side for texts that are not neutral. data must have a 0..n-1 index that matches p."""
    out = {}
    for name, g in data[data.split == split].groupby("src", sort=False):
        y, q = g.label.values.astype(int), p[g.index]
        h, sided = q.argmax(1), y != 1
        out[name] = dict(n=len(g), accuracy=round(float((h == y).mean() * 100), 2), macro_f1=round(macro_f1(y, h), 2),
                         pos_neg=round(float(((q[sided, 2] > q[sided, 0]) == (y[sided] == 2)).mean() * 100), 2))
    return out


def mean_dev_f1(data, p) -> float:
    return float(np.mean([v["macro_f1"] for v in score(data, p, "dev").values()]))
