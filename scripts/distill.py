#!/usr/bin/env python3
"""Stage 2: teach the stage 1 model to give the average answer of itself and a public tweet model.

    python scripts/distill.py --student models/stage1 --out models/final     # about 45 minutes on a T4

Unlabelled YouTube and Reddit comments learn from that average alone, labelled texts half from it and half from the label.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import AMP, DEVICE, NAMES, PUBLIC_MODEL, Average, batches, collate, encode, layer_groups, mean_dev_f1, probabilities, seed


def load(path: str):
    model = AutoModelForSequenceClassification.from_pretrained(path).float().to(DEVICE)
    assert [model.config.id2label[i].lower() for i in range(3)] == NAMES, model.config.id2label
    return AutoTokenizer.from_pretrained(path), model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/stage2.parquet")
    parser.add_argument("--student", default="models/stage1")
    parser.add_argument("--public", default=PUBLIC_MODEL)
    parser.add_argument("--out", default="models/final")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=6e-6)
    parser.add_argument("--limit", type=int, help="use only this many texts per source, to try the script")
    args = parser.parse_args()
    seed()

    data = pd.read_parquet(args.data)
    if args.limit:
        data = data.groupby(["split", "src"], group_keys=False).head(args.limit)
    data = data.reset_index(drop=True)
    p = {}
    for name, path in (("public", args.public), ("student before", args.student)):
        tok, model = load(path)
        p[name] = probabilities(tok, model, data.text, size=64)
        del model
        print("read by", path, flush=True)
    p["average"] = (p["public"] + p["student before"]) / 2

    rows = np.flatnonzero((data.split == "train").values)
    tok, model = load(args.student)
    X, target, label = encode(tok, data.text[rows], 128), p["average"][rows], data.label.values[rows].astype(int)
    plan = batches(X, args.batch)
    total, warm = len(plan), max(1, int(0.05 * len(plan)))
    opt = torch.optim.AdamW(layer_groups(model, args.lr))
    scaler, average = torch.amp.GradScaler(enabled=DEVICE == "cuda"), Average(model)
    running, started = 0.0, time.time()
    model.train()
    for step, b in enumerate(plan):
        for g in opt.param_groups:
            g["lr"] = g["base"] * min(1, (step + 1) / warm) * 0.5 * (1 + np.cos(np.pi * step / total))
        with torch.autocast(DEVICE, AMP):
            logits = model(**collate([X[j] for j in b])).logits
        logp = F.log_softmax(logits.float(), -1)
        t, y = torch.tensor(target[b], device=DEVICE), torch.tensor(label[b], device=DEVICE)
        kl = (t * (t.clamp_min(1e-7).log() - logp)).sum(-1)
        ce = F.nll_loss(logp, y.clamp_min(0), reduction="none")
        loss = torch.where(y >= 0, 0.5 * kl + 0.5 * ce, kl).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        running += loss.item()
        average.update(step + 1)
        if (step + 1) % 200 == 0:
            print(f"step {step + 1}/{total} loss {running / 200:.4f} {(time.time() - started) / 60:.0f} min", flush=True)
            running = 0.0
    average.apply()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)

    dev = np.flatnonzero((data.split == "dev").values)
    p["student after"] = np.zeros_like(p["average"])
    p["student after"][dev] = probabilities(tok, model, data.text[dev])
    print("mean macro-F1 on dev:", {k: round(mean_dev_f1(data, v), 2) for k, v in p.items()})
    print("saved", args.out)


if __name__ == "__main__":
    main()
