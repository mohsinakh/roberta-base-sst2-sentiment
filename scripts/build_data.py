#!/usr/bin/env python3
"""Download the public data and build the two training files.

    python scripts/build_data.py [--raw data/raw] [--out data]

Writes data/stage1.parquet (labelled training data, dev and test) and data/stage2.parquet (the same dev and test plus
unlabelled comments and forum dev data). Columns: text, label (0 negative, 1 neutral, 2 positive, -1 none), src, split.
Texts that share an eight-word run with a dev or test text are removed from training. About 2 GB is downloaded.
"""
import argparse
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HUB = "https://huggingface.co/datasets/"
FILES = {
    "sst2_train": "stanfordnlp/sst2/resolve/main/data/train-00000-of-00001.parquet",
    "sst2_validation": "stanfordnlp/sst2/resolve/main/data/validation-00000-of-00001.parquet",
    "imdb_train": "stanfordnlp/imdb/resolve/main/plain_text/train-00000-of-00001.parquet",
    "imdb_test": "stanfordnlp/imdb/resolve/main/plain_text/test-00000-of-00001.parquet",
    "yelp_train": "fancyzhx/yelp_polarity/resolve/main/plain_text/train-00000-of-00001.parquet",
    "yelp_test": "fancyzhx/yelp_polarity/resolve/main/plain_text/test-00000-of-00001.parquet",
    "amazon_train": "fancyzhx/amazon_polarity/resolve/main/amazon_polarity/train-00000-of-00004.parquet",
    "amazon_test": "fancyzhx/amazon_polarity/resolve/main/amazon_polarity/test-00000-of-00001.parquet",
    "tweets_train": "cardiffnlp/tweet_eval/resolve/main/sentiment/train-00000-of-00001.parquet",
    "tweets_validation": "cardiffnlp/tweet_eval/resolve/main/sentiment/validation-00000-of-00001.parquet",
    "tweets_test": "cardiffnlp/tweet_eval/resolve/main/sentiment/test-00000-of-00001.parquet",
    "reddit_train": "google-research-datasets/go_emotions/resolve/main/simplified/train-00000-of-00001.parquet",
    "reddit_validation": "google-research-datasets/go_emotions/resolve/main/simplified/validation-00000-of-00001.parquet",
    "reddit_test": "google-research-datasets/go_emotions/resolve/main/simplified/test-00000-of-00001.parquet",
    "reddit_raters": "google-research-datasets/go_emotions/resolve/main/raw/train-00000-of-00001.parquet",
    **{f"dynasent_{r}_{s}": f"tasksource/dynasent/resolve/main/{r}/{s}.parquet"
       for r in ("r1", "r2") for s in ("train", "validation", "test")},
    "tweets2_test": "mteb/tweet_sentiment_extraction/resolve/main/test.jsonl",
    "youtube_unlabelled": "AmaanP314/youtube-comment-sentiment/resolve/main/youtube-comments-sentiment.csv",
    **{f"reddit_unlabelled_{i}": f"cowWhySo/reddit_top_comments/resolve/main/data/train-0000{i}-of-00026.parquet" for i in (0, 3, 8)},
}
# YouTube, Digg, MySpace, Twitter and forum comments rated by people (SentiStrength), as shared in this public repo
HUMAN_RATED = "https://github.com/felipebravom/SentimentDomain"

EMOTIONS = ("admiration amusement anger annoyance approval caring confusion curiosity desire disappointment disapproval disgust "
            "embarrassment excitement fear gratitude grief joy love nervousness optimism pride realization relief remorse "
            "sadness surprise neutral").split()
POSITIVE = set("admiration amusement excitement gratitude joy love optimism pride relief".split())
NEGATIVE = set("anger annoyance disappointment disapproval disgust embarrassment fear grief nervousness remorse sadness".split())
COMMON = set("the a an is are was i you it this that to of and in for on my your so not have be with".split())


def tidy(text: pd.Series, newlines: bool) -> pd.Series:
    text = text.astype(str).str.replace(r"<br\s*/?>", " ", regex=True)
    if newlines:   # reviews hold a written-out \n
        text = text.str.replace("\\n", " ", regex=False)
    for pattern, new in ((r"https?://\S+|www\.\S+", "http"), (r"@\w+", "@user"), (r"\s+", " ")):
        text = text.str.replace(pattern, new, regex=True)
    return text.str.strip()


def clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(text=tidy(d["text"], True))
    return d[d.text.str.len() > 2][["text", "label"]].reset_index(drop=True)


def runs(text: str, k: int = 8) -> set[str]:
    """Every run of k words, and the whole text when it has at least four words."""
    w = re.sub(r"[^a-z0-9 ]", "", text.lower()).split()
    return ({" ".join(w)} if len(w) >= 4 else set()) | {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def emotion_class(names) -> int:
    """approval, caring, desire, confusion, curiosity, realization and surprise can go either way, so they are left out."""
    s = set(names)
    return 2 if s and s <= POSITIVE else 0 if s and s <= NEGATIVE else 1 if s == {"neutral"} else -1


class Raw:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        file = self.folder / (name + Path(FILES[name]).suffix)
        if not file.exists():
            print("downloading", name, flush=True)
            part = file.with_suffix(".part")
            urllib.request.urlretrieve(HUB + FILES[name], part)
            part.rename(file)
        return file

    def table(self, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.path(name))

    def human_rated(self, file: str, encoding: str) -> pd.DataFrame:
        """Each comment has a positive and a negative strength from 1 to 5; the stronger one is the label."""
        repo = self.folder / "SentimentDomain"
        if not repo.exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", HUMAN_RATED, str(repo)], check=True)
        rows = []
        for line in open(repo / "datasets/6humancoded" / file, encoding=encoding).read().splitlines()[1:]:
            parts = line.split("\t", 2)
            try:
                rows.append((int(parts[0]), int(parts[1]), parts[2]))
            except (ValueError, IndexError):
                pass
        d = pd.DataFrame(rows, columns=["p", "n", "text"])
        d["label"] = np.sign(d.p - d.n) + 1
        d["clear"] = ((d.p - d.n).abs() >= 2) | ((d.p == 1) & (d.n == 1))
        return d


def two_way(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(label=d.label * 2)


def sample(d: pd.DataFrame, n: int) -> pd.DataFrame:
    return d.sample(min(n, len(d)), random_state=5)


def balanced(d: pd.DataFrame, n: int) -> pd.DataFrame:
    return pd.concat([d[d.label == c].sample(n // 2, random_state=0) for c in (0, 2)])


def stage1(raw: Raw) -> pd.DataFrame:
    def sst2(split): return two_way(raw.table(f"sst2_{split}").rename(columns={"sentence": "text"}))
    def amazon(split):
        d = raw.table(f"amazon_{split}")
        return two_way(d.assign(text=d.title + ". " + d.content))
    def reddit(split):
        d = raw.table(f"reddit_{split}")
        d["label"] = [emotion_class(EMOTIONS[i] for i in labels) for labels in d.labels]
        return d[d.label >= 0]
    def reddit_agreed():
        """Held-out Reddit comments where at least three raters each gave the same class."""
        d = raw.table("reddit_raters")
        d = d[d.id.isin(set(raw.table("reddit_test").id))].copy()
        d["c"] = [emotion_class(EMOTIONS[j] for j in np.flatnonzero(v)) for v in d[EMOTIONS].values]
        g = d.groupby("id").agg(text=("text", "first"), lo=("c", "min"), hi=("c", "max"), n=("c", "size"))
        g = g[(g.lo == g.hi) & (g.lo >= 0) & (g.n >= 3)]
        return g.assign(label=g.lo)
    def dynasent(split, rounds=("r1", "r2")):
        d = pd.concat([raw.table(f"dynasent_{r}_{split}") for r in rounds]).rename(columns={"sentence": "text"})
        return d.assign(label=d.gold_label.map({"negative": 0, "neutral": 1, "positive": 2}))

    youtube, digg = raw.human_rated("YouTube3407.txt", "latin-1"), raw.human_rated("digg1084.txt", "utf-8-sig")
    test = {
        "sst2": sst2("validation"), "imdb": balanced(two_way(raw.table("imdb_test")), 1000),
        "yelp": balanced(two_way(raw.table("yelp_test")), 1000), "amazon": balanced(amazon("test"), 1000),
        "tweets": sample(raw.table("tweets_test"), 3000), "dynasent": dynasent("test"), "reddit_agreed": reddit_agreed(),
        "UNSEEN_youtube_all": youtube, "UNSEEN_youtube_clear": youtube[youtube.clear],
        "UNSEEN_digg_all": digg, "UNSEEN_digg_clear": digg[digg.clear],
        "UNSEEN_tweets2": pd.read_json(raw.path("tweets2_test"), lines=True),
    }
    dev = {"tweets": raw.table("tweets_validation"), "dynasent": sample(dynasent("validation"), 1500),
           "reddit": sample(reddit("validation"), 1500)}
    train = {
        "sst2": sample(sst2("train"), 30000), "imdb": sample(two_way(raw.table("imdb_train")), 10000),
        "yelp": sample(two_way(raw.table("yelp_train")), 13000), "amazon": sample(amazon("train"), 16000),
        "tweets": raw.table("tweets_train"), "reddit": reddit("train"),
        "dynasent": pd.concat([sample(d, 20000) for _, d in dynasent("train", ["r1"]).groupby("gold_label")] + [dynasent("train", ["r2"])]),
    }
    test, dev = {k: clean(d) for k, d in test.items()}, {k: clean(d) for k, d in dev.items()}
    held = set().union(*[runs(t) for d in [*test.values(), *dev.values()] for t in d.text])
    out = []
    for name, d in train.items():
        d = clean(d).drop_duplicates("text")
        keep = [not (runs(t) & held) for t in d.text]
        print(f"stage 1 {name}: {sum(keep)} kept, {len(d) - sum(keep)} removed for overlap", flush=True)
        d = d[keep].copy()
        long = d.text.str.len() > 1100   # the model reads only the start and the end
        d.loc[long, "text"] = d.text[long].str[:350] + " " + d.text[long].str[-700:]
        out.append(d.assign(src=name, split="train"))
    out += [d.assign(src=name, split=split) for split, sets in (("dev", dev), ("test", test)) for name, d in sets.items()]
    return pd.concat(out, ignore_index=True).astype({"label": "int8"})


def english(text: str) -> bool:
    w = re.findall(r"[a-z']+", text.lower())
    return (len(w) >= 2 and sum(c.isascii() for c in text) / len(text) > 0.85
            and (len(w) < 5 or sum(x in COMMON for x in w) / len(w) > 0.12))


def stage2(raw: Raw, first: pd.DataFrame) -> pd.DataFrame:
    held = first[first.split != "train"]
    forums = pd.concat([raw.human_rated(file, enc).assign(src=name) for name, file, enc in (
        ("myspace", "1041MySpace.txt", "utf-8-sig"), ("tweets_ss", "twitter4242.txt", "latin-1"),
        ("runners_forum", "rw1046.txt", "latin-1"), ("bbc_forum", "bbc1000.txt", "utf-8-sig"))])
    forums["text"] = tidy(forums.text, False)
    forums = forums[forums.text.str.len() > 2].assign(split="dev")
    seen = set().union(*[runs(t) for t in [*held.text, *forums.text]])

    youtube = pd.read_csv(raw.path("youtube_unlabelled"), usecols=["CommentText", "VideoID"]).groupby("VideoID").head(40).CommentText
    reddit = pd.concat([pq.ParquetFile(raw.path(f"reddit_unlabelled_{i}")).read(columns=["top_comment"]).to_pandas()
                        .top_comment.sample(60000, random_state=2) for i in (0, 3, 8)])
    out = []
    for name, s, n in (("youtube_unlabelled", youtube, 60000), ("reddit_unlabelled", reddit, 50000)):
        s = tidy(s, False)
        s = s[(s.str.len() > 5) & (s.str.len() < 600) & ~s.isin(["[deleted]", "[removed]"])].drop_duplicates()
        s = s.sample(min(len(s), n * 3), random_state=11)
        s = s[[english(t) for t in s]]
        s = s[[not (runs(t) & seen) for t in s]][:n]
        print(f"stage 2 {name}: {len(s)}", flush=True)
        out.append(pd.DataFrame({"text": s.values, "label": -1, "src": name, "split": "train"}))
    labelled = first[first.split == "train"]
    labelled = labelled[[not (runs(t) & seen) for t in labelled.text]]
    share = dict(sst2=8000, imdb=4000, yelp=5000, amazon=6000, tweets=14000, reddit=16000, dynasent=17000)
    out += [d.sample(share[name], random_state=4) for name, d in labelled.groupby("src")] + [held, forums]
    return pd.concat(out, ignore_index=True)[["text", "label", "src", "split"]].astype({"label": "int8"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="where downloads are kept")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    raw = Raw(args.raw)
    args.out.mkdir(parents=True, exist_ok=True)
    first = stage1(raw)
    first.to_parquet(args.out / "stage1.parquet", compression="zstd")
    second = stage2(raw, first)
    second.to_parquet(args.out / "stage2.parquet", compression="zstd")
    print(second.groupby(["split", "src"], sort=False).size().to_string())


if __name__ == "__main__":
    main()
