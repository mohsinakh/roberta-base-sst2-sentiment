#!/usr/bin/env python3
"""Stage 1: fine-tune a model that was pretrained on tweets to answer negative, neutral or positive.

    python scripts/build_data.py
    python scripts/train.py --out models/stage1        # about 80 minutes on a T4
"""
import argparse
import time

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from common import AMP, DEVICE, NAMES, PRETRAINED, Average, batches, collate, encode, layer_groups, seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/stage1.parquet")
    parser.add_argument("--base", default=PRETRAINED)
    parser.add_argument("--out", default="models/stage1")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--limit", type=int, help="use only this many training texts, to try the script")
    args = parser.parse_args()
    seed()

    data = pd.read_parquet(args.data)
    data = data[data.split == "train"]
    if args.limit:
        data = data.sample(args.limit, random_state=0)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=3, id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)}).float().to(DEVICE)
    X, Y = encode(tok, data.text, 128), data.label.astype(int).tolist()
    total = args.epochs * -(-len(X) // args.batch)
    opt = torch.optim.AdamW(layer_groups(model, args.lr))
    schedule = get_cosine_schedule_with_warmup(opt, int(0.06 * total), total)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler, average = torch.amp.GradScaler(enabled=DEVICE == "cuda"), Average(model)
    step, running, started = 0, 0.0, time.time()
    model.train()
    for _ in range(args.epochs):
        for b in batches(X, args.batch):
            with torch.autocast(DEVICE, AMP):
                logits = model(**collate([X[j] for j in b])).logits
            loss = loss_fn(logits.float(), torch.tensor([Y[j] for j in b], device=DEVICE))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            schedule.step()
            opt.zero_grad()
            step, running = step + 1, running + loss.item()
            average.update(step)
            if step % 200 == 0:
                print(f"step {step}/{total} loss {running / 200:.4f} {(time.time() - started) / 60:.0f} min", flush=True)
                running = 0.0
    average.apply()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
