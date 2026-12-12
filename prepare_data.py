"""This file is to Build the 1,800-record refined TweetEval sentiment subset and the cleaned official test set.

Input : data/{train,test}_{text,labels}.txt  (TweetEval sentiment, cardiffnlp/tweeteval)
Output: artifacts/refined_1800.csv, artifacts/official_test_refined.csv, artifacts/dataset_summary.json
Labels: 0 = negative, 1 = neutral, 2 = positive
"""
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "artifacts"
OUT.mkdir(exist_ok=True)
NAMES = {0: "negative", 1: "neutral", 2: "positive"}
SEED = 42


def load(split: str) -> pd.DataFrame:
    texts = [line.rstrip("\n") for line in open(DATA / f"{split}_text.txt", encoding="utf8")]
    labels = [int(line.strip()) for line in open(DATA / f"{split}_labels.txt", encoding="utf8") if line.strip()]
    assert len(texts) == len(labels), split
    return pd.DataFrame({"text": texts, "label": labels})


def clean(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    text = re.sub(r"https?://\S+|www\.\S+", "URL", text)
    text = re.sub(r"@\w+", "@user", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def refine(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].map(clean)
    n0 = len(df)
    df = df[df["text"].str.len() >= 10]              # drop fragments
    df = df.drop_duplicates(subset="text", keep="first")  # drop exact duplicates
    df = df.reset_index(drop=True)
    print(f"refine: {n0} -> {len(df)} records")
    return df


if __name__ == "__main__":
    train = refine(load("train"))
    subset, _ = train_test_split(train, train_size=1800, stratify=train["label"], random_state=SEED)
    subset = subset.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    subset["label_name"] = subset["label"].map(NAMES)
    subset.insert(0, "record_id", range(1, len(subset) + 1))
    subset.to_csv(OUT / "refined_1800.csv", index=False)

    test = refine(load("test"))
    test["label_name"] = test["label"].map(NAMES)
    test.to_csv(OUT / "official_test_refined.csv", index=False)

    summary = {
        "source": "TweetEval sentiment (train 45615 lines; test 12284 lines)",
        "refined_pool_train": int(len(train)),
        "subset_records": int(len(subset)),
        "subset_class_counts": {NAMES[k]: int(v) for k, v in subset["label"].value_counts().sort_index().items()},
        "subset_class_share_percent": {NAMES[k]: round(100 * v / len(subset), 2) for k, v in subset["label"].value_counts().sort_index().items()},
        "official_test_records": int(len(test)),
        "official_test_class_counts": {NAMES[k]: int(v) for k, v in test["label"].value_counts().sort_index().items()},
        "seed": SEED,
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
