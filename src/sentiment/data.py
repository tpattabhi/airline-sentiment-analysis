"""Loading, auditing, de-duplicating and splitting the Twitter US Airline Sentiment data.

The unit of analysis is one tweet. The raw file has 14,640 rows, but some tweets appear more than once
(the same ``tweet_id`` annotated twice), sometimes with different labels. ``clean`` keeps one row per
tweet and records what happened to every raw row, so the counts always reconcile to 14,640.

Identical texts posted as different tweets (for example many customers writing "@AmericanAir thanks!")
are genuine, separate pieces of feedback and are kept. They are, however, placed in the same split and
the same cross-validation fold (``make_splits`` groups by normalized text), so a model is never tested
on a text it saw word-for-word in training.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import DATA_PATH, DATA_SHA256, LABELS, N_FOLDS, SEED, TEST_SIZE

# In the Kaggle file the airline column says "Delta" for tweets that are addressed to @JetBlue
# (2,218 of the 2,222 rows mention @JetBlue and only 6 mention @Delta; see notebook Section 2).
AIRLINE_FIX = {"Delta": "JetBlue"}


def sha256(path: Path) -> str:
    """SHA-256 of a file, used to confirm that the data are exactly the published version."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tweets(path: Path = DATA_PATH, check_hash: bool = True) -> pd.DataFrame:
    """Read ``Tweets.csv`` and check its checksum against the published version."""
    if check_hash:
        digest = sha256(path)
        if digest != DATA_SHA256:
            raise ValueError(
                f"{path} has SHA-256 {digest}, expected {DATA_SHA256}. " "Download the file again (see data/README.md)."
            )
    df = pd.read_csv(path)
    df["tweet_created"] = pd.to_datetime(df["tweet_created"].str.slice(0, 19))  # local time; offset dropped
    return df


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep one row per tweet and return ``(clean_df, accounting)``.

    Rules, applied in order:
      1. Rows that repeat a ``tweet_id`` whose copies disagree on the sentiment label: all copies are
         removed, because the label is ambiguous.
      2. Rows that repeat a ``tweet_id`` whose copies agree: the copy with the highest annotator
         confidence is kept and the others are removed as duplicates.
    ``accounting`` has one row per rule with the number of raw rows it kept or removed; its total
    equals ``len(raw)``.
    """
    df = raw.copy()
    df["row_number"] = np.arange(len(df))
    n_labels = df.groupby("tweet_id")["airline_sentiment"].transform("nunique")
    conflicting = df[n_labels > 1]
    df = df[n_labels == 1]
    df = df.sort_values(["tweet_id", "airline_sentiment_confidence", "row_number"], ascending=[True, False, True])
    dup_mask = df.duplicated("tweet_id", keep="first")
    duplicates = df[dup_mask]
    df = df[~dup_mask].sort_values("row_number")

    df["airline"] = df["airline"].replace(AIRLINE_FIX)
    df = df.drop(columns="row_number").reset_index(drop=True)

    accounting = pd.DataFrame(
        [
            ("Raw rows in Tweets.csv", len(raw), ""),
            (
                "Removed: repeated tweet_id with conflicting sentiment labels",
                -len(conflicting),
                f"{conflicting['tweet_id'].nunique()} tweets, all copies removed",
            ),
            (
                "Removed: repeated tweet_id with the same label (duplicate copy)",
                -len(duplicates),
                "highest-confidence copy kept",
            ),
            ("Tweets analysed", len(df), ""),
        ],
        columns=["step", "rows", "detail"],
    )
    assert len(raw) - len(conflicting) - len(duplicates) == len(df), "row accounting does not reconcile"
    return df, accounting


def describe(df: pd.DataFrame) -> dict:
    """Summary statistics reported in the paper's Data Collection section."""
    counts = df["airline_sentiment"].value_counts().reindex(LABELS)
    return {
        "n_tweets": int(len(df)),
        "date_min": str(df["tweet_created"].min()),
        "date_max": str(df["tweet_created"].max()),
        "label_counts": counts.astype(int).to_dict(),
        "label_shares": (counts / len(df)).round(4).to_dict(),
        "airline_counts": df["airline"].value_counts().astype(int).to_dict(),
        "confidence_mean": round(float(df["airline_sentiment_confidence"].mean()), 4),
        "confidence_share_full": round(float((df["airline_sentiment_confidence"] == 1).mean()), 4),
        "confidence_share_below_0_5": round(float((df["airline_sentiment_confidence"] < 0.5).mean()), 4),
        "text_length_chars_median": float(df["text"].str.len().median()),
        "text_length_words_median": float(df["text"].str.split().str.len().median()),
        "negativereason_counts": df["negativereason"].value_counts().astype(int).to_dict(),
        "duplicate_texts_different_tweets": int(df["text"].duplicated().sum()),
    }


def text_groups(texts: pd.Series) -> np.ndarray:
    """Group id per tweet: identical texts (ignoring case, mentions, URLs and spacing) share a group."""
    key = (
        texts.str.lower()
        .str.replace(r"https?://\S+", "", regex=True)
        .str.replace(r"@\w+", "", regex=True)
        .str.replace(r"[^\w\s]", "", regex=True)
        .str.split()
        .str.join(" ")
    )
    return pd.factorize(key)[0]


def make_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Assign every tweet to the test set (``TEST_SIZE``, about 20%) or to one of ``N_FOLDS`` training CV folds.

    Both levels use ``StratifiedGroupKFold``: the class mix is preserved and identical texts stay
    together. Returns a frame with ``tweet_id``, ``split`` ("train"/"test") and ``cv_fold`` (0-4 for
    training tweets, -1 for test tweets). The function is deterministic for a given seed, so the
    notebook and the DistilBERT script always use the same split.
    """
    y = df["airline_sentiment"].to_numpy()
    groups = text_groups(df["text"])
    outer = StratifiedGroupKFold(n_splits=int(round(1 / TEST_SIZE)), shuffle=True, random_state=seed)
    train_idx, test_idx = next(outer.split(df, y, groups))
    out = pd.DataFrame({"tweet_id": df["tweet_id"].to_numpy(), "split": "train", "cv_fold": -1})
    out.loc[test_idx, "split"] = "test"
    inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(inner.split(train_idx, y[train_idx], groups[train_idx])):
        out.loc[train_idx[val_idx], "cv_fold"] = fold
    return out


def load_analysis_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: raw file → cleaned tweets with ``split`` and ``cv_fold`` columns.

    Returns ``(df, accounting, raw)``.
    """
    raw = load_tweets()
    df, accounting = clean(raw)
    splits = make_splits(df)
    df = df.merge(splits, on="tweet_id", validate="one_to_one")
    return df, accounting, raw
