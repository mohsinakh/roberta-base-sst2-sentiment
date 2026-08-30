# Fine-tuning RoBERTa on GLUE SST-2 for sentiment analysis

A simple, reproducible walkthrough of fine-tuning `roberta-base` on the SST-2 sentiment dataset. The goal was to take a pretrained model, adapt it to a two-class sentiment task, and publish the result so it can be loaded with two lines of code.

The final checkpoint from this run, `checkpoint-3750`, scores 83.83% accuracy on the SST-2 validation set.

---

## The best result: checkpoint-3750

This repository centers around `checkpoint-3750`, the final checkpoint produced during training. Training ran for 3 epochs (3,750 optimizer steps), and this last checkpoint reached the lowest training loss of the run, dropping from roughly 0.69 down to 0.36.

The model is published on the Hugging Face Hub so anyone can load it directly:

- Model: https://huggingface.co/mohsinakh/roberta-base-sst2-sentiment
- Repo ID: `mohsinakh/roberta-base-sst2-sentiment`

Loading it looks like this:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained("mohsinakh/roberta-base-sst2-sentiment")
tokenizer = AutoTokenizer.from_pretrained("mohsinakh/roberta-base-sst2-sentiment")
```

---

## What this project does

- Loads the SST-2 dataset (Stanford Sentiment Treebank, the binary sentiment task from GLUE).
- Fine-tunes `roberta-base` using the Hugging Face `Trainer`.
- Trains on the first 6,000 review sentences for 3 epochs.
- Saves a checkpoint every 500 steps, so `checkpoint-3750` ends up being the final and best model.
- Evaluates the result on the held-out validation split.
- Publishes the model to the Hugging Face Hub.

The task is straightforward: given a movie-review sentence, predict whether the sentiment is positive (1) or negative (0).

---

## Results

| Metric | Value |
|--------|-------|
| Model | `roberta-base` (12 layers, ~125M parameters) |
| Dataset | SST-2 (6,000 train / 872 validation / 1,821 test) |
| Steps | 3 epochs x 1,250 = 3,750 |
| Final training loss | 0.364 (started at 0.686) |
| Validation accuracy | 83.83% (SST-2 dev, 872 examples) |
| Published checkpoint | `checkpoint-3750` |

The training loss over time:

| Step | Loss |
|------|------|
| 500 | 0.6855 |
| 1,000 | 0.6077 |
| 1,500 | 0.5445 |
| 2,000 | 0.5054 |
| 2,500 | 0.4521 |
| 3,000 | 0.3854 |
| 3,500 to 3,750 | 0.3636 to 0.364 |

---

## Running the notebook

The notebook in `notebooks/finetune_roberta_sst2_sentiment.ipynb` walks through the whole flow: loading data, tokenizing, training, evaluating the final checkpoint, and publishing to the Hub. It is designed to run on a free T4 GPU in Google Colab. To publish from the notebook you will need a write token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

---

## Repository structure

```
.
├── notebooks/
│   └── finetune_roberta_sst2_sentiment.ipynb   # the full tutorial notebook
├── checkpoint-3750/                            # the best checkpoint, ready for the Hub
│   ├── config.json                             # RoBERTa classification config (2 labels)
│   ├── model.safetensors                       # fine-tuned weights
│   ├── tokenizer.json                          # tokenizer data
│   ├── tokenizer_config.json                   # tokenizer settings
│   ├── trainer_state.json                      # training log (loss per step)
│   └── README.md                               # the Hugging Face model card
├── scripts/
│   ├── evaluate_sst2.py                        # evaluate the checkpoint on SST-2
│   └── upload_to_hf.py                         # push the checkpoint to the Hub
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Training configuration

| Setting | Value |
|---------|-------|
| Base model | `roberta-base` |
| Batch size | 8 |
| Epochs | 3 |
| Learning rate | 5e-5 |
| Weight decay | 0.01 |
| Optimizer | AdamW |
| Validation | every 500 steps |
| Checkpointing | every 500 steps (`checkpoint-500` through `checkpoint-3750`) |
| Metric | Accuracy (GLUE SST-2) |

---

## Publishing to Hugging Face

From inside the notebook, section 8 covers this. The quick version:

```python
from huggingface_hub import notebook_login

notebook_login()  # enter a write token

model.push_to_hub("mohsinakh/roberta-base-sst2-sentiment")
tokenizer.push_to_hub("mohsinakh/roberta-base-sst2-sentiment")
```

There is also a script in `scripts/upload_to_hf.py` if you prefer the command line. The model for this repository is already live at:

```
https://huggingface.co/mohsinakh/roberta-base-sst2-sentiment
```

Just `git clone https://github.com/mohsinakh/roberta-base-sst2-sentiment` and you can start from there.

---

## Reproducing locally

```bash
git clone https://github.com/mohsinakh/roberta-base-sst2-sentiment
cd roberta-base-sst2-sentiment

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you want to run the notebook headlessly:

```bash
jupyter nbconvert --to notebook --execute notebooks/finetune_roberta_sst2_sentiment.ipynb
```

---

## A note on the accuracy number

The 83.83% figure comes from running the checkpoint against the 872-example validation split. The official SST-2 test split ships with its labels hidden, so it can only be used for sample predictions rather than a final score.

---

## References

- [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692)
- [GLUE benchmark and SST-2](https://gluebenchmark.com/)
- [Transformers Trainer documentation](https://huggingface.co/docs/transformers/main_classes/trainer)
- [`roberta-base`](https://huggingface.co/roberta-base)
