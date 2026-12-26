#!/usr/bin/env python3
"""Score any two-way or three-way sentiment model on every test set.

    python scripts/evaluate.py mohsinakh/sentiment-sense-roberta-large
"""
import argparse
import json

import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DEVICE, probabilities, score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--data", default="data/stage2.parquet")
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    parser.add_argument("--save", help="write the scores to this JSON file")
    args = parser.parse_args()
    data = pd.read_parquet(args.data)
    data = data[data.split == args.split].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).float().to(DEVICE)
    p = probabilities(tok, model, data.text)
    result = score(data, p, args.split)
    sure = p.max(1) >= 0.9
    print(f"{'test set':24}{'texts':>7}{'accuracy':>10}{'macro-F1':>10}{'pos/neg':>9}   when at least 90% confident")
    for name, r in result.items():
        g = data.index[data.src == name]
        right = p[g].argmax(1) == data.label.values[g]
        kept = sure[g]
        r["accuracy_at_90"] = round(float(right[kept].mean() * 100), 2) if kept.any() else None
        r["kept_at_90"] = round(float(np.mean(kept) * 100), 1)
        print(f"{name:24}{r['n']:>7}{r['accuracy']:>10}{r['macro_f1']:>10}{r['pos_neg']:>9}   {r['accuracy_at_90']} on {r['kept_at_90']}% of texts")
    if args.save:
        json.dump(result, open(args.save, "w"), indent=1)


if __name__ == "__main__":
    main()
