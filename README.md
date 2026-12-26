# Sentiment Sense: sentiment models for reviews and social media

Training code, data preparation and honest test scores for two models:

| Model | Answers | Use it for |
|---|---|---|
| [`mohsinakh/sentiment-sense-roberta-large`](https://huggingface.co/mohsinakh/sentiment-sense-roberta-large) | negative, neutral, positive | comments, posts and reviews |
| [`mohsinakh/roberta-base-sst2-sentiment`](https://huggingface.co/mohsinakh/roberta-base-sst2-sentiment) | negative, positive | the original SST-2 tutorial model |

```python
from transformers import pipeline

classify = pipeline("text-classification", model="mohsinakh/sentiment-sense-roberta-large", truncation=True, max_length=256)
classify(["This tutorial saved my weekend", "Is there a part two?", "Two hours I will never get back"])
```

In the training data, links are written as `http` and user names as `@user`. Doing the same with your texts gives the most reliable results.

## Results

Three-way accuracy in percent. The original model has no neutral answer, so it gets every neutral text wrong.

| Test set | Texts | Original model | Public tweet model | This model |
|---|---|---|---|---|
| YouTube comments ¹ | 3,406 | 58.3 | **73.8** | 73.7 |
| Digg comments ¹ | 1,077 | 58.6 | **67.8** | 66.9 |
| Second tweet set ¹ | 3,534 | 50.6 | 71.3 | **71.5** |
| Tweets (TweetEval) | 3,000 | 42.6 | 72.0 | **72.5** |
| Reddit, raters agree ² | 1,241 | 64.6 | 82.0 | **88.5** |
| DynaSent | 4,320 | 45.8 | 65.2 | **84.4** |
| SST-2 | 872 | 83.7 | 71.2 | **95.3** |
| IMDB | 1,000 | 80.4 | 68.7 | **95.2** |
| Yelp | 1,000 | 87.4 | 81.3 | **97.0** |
| Amazon | 1,000 | 85.2 | 88.7 | **96.9** |

¹ No labels from this source were used for training. Unlabelled YouTube comments from a different data set were. The human ratings come from the SentiStrength data sets.<br>
² Held-out GoEmotions comments where at least three raters each gave the same class. This is easier than Reddit in general.

**Clearly one side or the other.** How often the model picks the right side when the text is positive or negative:

| Test set | Original model | Public tweet model | This model |
|---|---|---|---|
| YouTube comments ¹ | 81.6 | 93.0 | **93.5** |
| Digg comments ¹ | 80.7 | 89.4 | **90.0** |
| Second tweet set ¹ | 85.0 | 92.5 | **92.8** |
| Tweets (TweetEval) | 83.7 | 95.1 | **95.9** |
| Reddit, raters agree ² | 90.3 | 94.4 | **98.0** |
| DynaSent | 68.8 | 77.3 | **91.3** |

**Only when it is sure.** Accuracy of this model on the texts where its confidence is at least 90%:

| Test set | Accuracy | Share of texts answered |
|---|---|---|
| YouTube comments ¹ | 92.3 | 45% |
| Digg comments ¹ | 93.1 | 23% |
| Second tweet set ¹ | 89.5 | 40% |
| Tweets (TweetEval) | 92.8 | 21% |
| Reddit, raters agree ² | 98.9 | 51% |
| DynaSent | 96.5 | 41% |
| SST-2 | 99.0 | 67% |
| IMDB | 98.9 | 63% |
| Yelp | 99.0 | 82% |
| Amazon | 99.6 | 82% |

All scores, including macro-F1, are in [`results/scores.json`](results/scores.json).

### Limits

- **Neutral is the hard part.** People often disagree about it, so three-way scores on real comments stay around 67 to 74%.
- **The public tweet model is as good on comment sites that this model never got labels for.** On YouTube and Digg it is level or slightly ahead. This model is clearly better on Reddit, reviews and DynaSent.
- **One run, one seed.** Differences of about a point between models can be chance.
- English only, trained on short texts. Long texts are cut to their start and end in the reported scores.
- Some of the training data has unknown or restrictive terms (for example Yelp and TweetEval). Check them before commercial use.

## How it was trained

1. **Data.** `scripts/build_data.py` builds 213,100 labelled texts from SST-2, IMDB, Yelp, Amazon, TweetEval, GoEmotions (Reddit) and DynaSent. Any training text that shares an eight-word run with a dev or test text is removed.
2. **Stage 1.** `scripts/train.py` fine-tunes [`twitter-roberta-large`](https://huggingface.co/cardiffnlp/twitter-roberta-large-2022-154m), which was pretrained on tweets, for 2 epochs: batch 32, learning rate 1e-5 with lower rates for earlier layers, warmup and cosine decay, label smoothing, and averaged weights.
3. **Stage 2.** The average of stage 1 and the [public tweet model](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) scored best on dev data. `scripts/distill.py` teaches that average to one model, using 110,000 unlabelled YouTube and Reddit comments and 70,000 labelled texts. The result matches the pair: 70.63 against 70.61 mean macro-F1 on dev.

Models were chosen on dev data only, which includes four forum and social media sets that stage 1 and stage 2 did not train on.

```bash
git clone https://github.com/mohsinakh/roberta-base-sst2-sentiment
cd roberta-base-sst2-sentiment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/build_data.py                                          # downloads about 2 GB
python scripts/train.py --out models/stage1                           # about 80 minutes on a T4
python scripts/distill.py --student models/stage1 --out models/final  # about 45 minutes on a T4
python scripts/evaluate.py models/final
```

Add `--limit 200` to `train.py`, or `--limit 10` to `distill.py`, for a quick try without a GPU. The published model was trained with the same settings on free Colab and Kaggle GPUs. These scripts are a tidied version of the ones used there, tested with small runs.

## The original SST-2 model, and what held it back

[The notebook](notebooks/finetune_roberta_sst2_sentiment.ipynb) fine-tunes `roberta-base` on SST-2 and scores 83.83% on the validation set. That is low for this model, and the training settings were the reason:

| Run | Training sentences | Settings | SST-2 validation accuracy |
|---|---|---|---|
| Published model | 10,000 | batch 8, learning rate 5e-5, no warmup | 83.83% |
| Safer settings | 10,000 | batch 32, 2e-5, 10% warmup, 3 epochs | 93.35% |
| Safer settings, all data | 67,349 | batch 32, 2e-5, 6% warmup, 2 epochs | 94.04% |

The settings were changed together, one seed each. An earlier version of this page said 6,000 training sentences. The published training log shows 10,000: 3 epochs of 1,250 steps with batch 8.

## Files

```
notebooks/finetune_roberta_sst2_sentiment.ipynb   the original SST-2 walkthrough
scripts/build_data.py                             downloads and builds the training, dev and test data
scripts/train.py, scripts/distill.py              the two training stages
scripts/evaluate.py                               scores any sentiment model on every test set
scripts/common.py                                 shared code
scripts/evaluate_sst2.py, scripts/upload_to_hf.py helpers for the original model
results/scores.json                               all test scores
```

Model weights are on the Hugging Face Hub, not in this repository.

## References

- [RoBERTa](https://arxiv.org/abs/1907.11692), [TimeLMs](https://arxiv.org/abs/2202.03829) (the tweet models), [TweetEval](https://arxiv.org/abs/2010.12421)
- [GoEmotions](https://arxiv.org/abs/2005.00547), [DynaSent](https://arxiv.org/abs/2012.15349), [SST-2 in GLUE](https://gluebenchmark.com/)
- [SentiStrength](http://sentistrength.wlv.ac.uk/), the human-rated YouTube, Digg and forum comments
