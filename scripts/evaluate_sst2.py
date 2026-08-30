#!/usr/bin/env python3
"""Standalone evaluation of the fine-tuned checkpoint on GLUE SST-2.

After training, load the published checkpoint-3750 and report honest accuracy
on the held-out SST-2 validation and test sets.

Usage:
    python scripts/evaluate_sst2.py [--ckpt checkpoint-3750] [--split validation]
"""
import argparse

import evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
)

metric = evaluate.load("glue", "sst2")


def compute_metrics(eval_preds):
    logits, labels = eval_preds
    preds = np.argmax(logits, axis=-1)
    return metric.compute(predictions=preds, references=labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoint-3750")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(args.ckpt)

    ds = load_dataset("stanfordnlp/sst2")[args.split]
    tokenized = ds.map(
        lambda x: tokenizer(x["sentence"], truncation=True), batched=True
    )

    trainer = Trainer(
        model=model,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    results = trainer.evaluate(tokenized)
    print(f"\n{args.split.capitalize()} accuracy: {results['eval_accuracy']:.4f}")
    print(results)


if __name__ == "__main__":
    main()
