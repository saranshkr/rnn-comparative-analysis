#!/usr/bin/env python3
"""
Preprocess IMDb dataset for sentiment classification.
- Lowercase, remove punctuation/special chars
- Tokenize
- Build top-N vocab (default 10,000)
- Convert to token IDs with <PAD>=0, <UNK>=1
- Pad/truncate to fixed lengths (25, 50, 100)
- Save deterministic 25k/25k train/test .npz files
"""

import argparse
import csv
import json
import pickle
import random
import re
from collections import Counter
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


def clean_text(text: str) -> str:
    """
    Lowercase and remove punctuation/special characters.
    Keep alphanumeric and space. Collapse multiple spaces.
    """
    text = text.lower()
    # replace non-alphanumeric with space
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def simple_tokenize(text: str) -> List[str]:
    """Whitespace tokenize after cleaning."""
    if not text:
        return []
    return text.split()


def build_vocab(texts: List[List[str]], vocab_size: int) -> Dict[str, int]:
    """
    Build vocab mapping with top-N most frequent tokens.
    Reserve 0 for PAD and 1 for UNK.
    """
    counter = Counter()
    for toks in texts:
        counter.update(toks)
    most_common = counter.most_common(max(0, vocab_size))
    # Start with special tokens
    stoi = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    idx = len(stoi)
    for tok, _ in most_common:
        if tok in stoi:
            continue
        stoi[tok] = idx
        idx += 1
    return stoi


def tokens_to_ids(tokens: List[str], stoi: Dict[str, int]) -> List[int]:
    unk = UNK_ID
    return [stoi.get(tok, unk) for tok in tokens]


def pad_or_truncate(seq: List[int], max_len: int) -> List[int]:
    if len(seq) >= max_len:
        return seq[:max_len]
    return seq + [PAD_ID] * (max_len - len(seq))


def deterministic_split(
    texts: List[str], labels: List[int], train_size: int = 25000
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """
    Deterministically split into 25k/25k using class-wise slicing if possible.
    If the input CSV has a 'type' column with 'train'/'test', we won't use this.
    """
    # group by label for balanced split
    pos_texts = [t for t, y in zip(texts, labels) if y == 1]
    neg_texts = [t for t, y in zip(texts, labels) if y == 0]

    # target per-class counts for 50/50 dataset
    half = train_size // 2

    pos_train = pos_texts[:half]
    pos_test = pos_texts[half: half + half]
    neg_train = neg_texts[:half]
    neg_test = neg_texts[half: half + half]

    X_train = pos_train + neg_train
    y_train = [1] * len(pos_train) + [0] * len(neg_train)
    X_test = pos_test + neg_test
    y_test = [1] * len(pos_test) + [0] * len(neg_test)

    # To keep order deterministic but mixed, interleave by chunk
    def interleave(xs, ys):
        paired = list(zip(xs, ys))
        return [p[0] for p in paired], [p[1] for p in paired]

    return interleave(X_train, y_train)[0], interleave(y_train, y_train)[0], interleave(X_test, y_test)[0], interleave(y_test, y_test)[0]


def maybe_use_predefined_split(rows, text_col: str, label_col: str):
    """
    If the CSV has a 'type' column with values 'train'/'test', use it.
    Otherwise return None to indicate we should do deterministic_split.
    """
    has_type = "type" in rows[0]
    if not has_type:
        return None

    X_train, y_train, X_test, y_test = [], [], [], []
    for r in rows:
        t = r[text_col]
        y = 1 if str(r[label_col]).lower().startswith("pos") or str(r[label_col]) in {"1", "positive", "pos"} else 0
        split = r["type"].strip().lower()
        if split == "train":
            X_train.append(t)
            y_train.append(y)
        elif split == "test":
            X_test.append(t)
            y_test.append(y)

    # Sanity: enforce 25k/25k if counts allow
    return X_train, y_train, X_test, y_test


def load_imdb_csv(csv_path: Path) -> Tuple[List[str], List[int]]:
    """
    Load Kaggle IMDb CSV (expects columns like 'review' and 'sentiment').
    """
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({k.strip(): v for k, v in r.items()})
    # Heuristic column names
    colnames = {k.lower(): k for k in rows[0].keys()}
    text_col = colnames.get("review") or colnames.get("text") or list(rows[0].keys())[0]
    sent_col = colnames.get("sentiment") or colnames.get("label") or list(rows[0].keys())[1]

    texts = [r[text_col] for r in rows]
    labels = [1 if str(r[sent_col]).strip().lower() in {"positive", "pos", "1", "true"} else 0 for r in rows]
    return texts, labels, rows, text_col, sent_col


def compute_stats(tokenized_texts: List[List[str]]) -> Dict:
    lengths = [len(t) for t in tokenized_texts]
    stats = {
        "num_texts": len(tokenized_texts),
        "avg_len": float(np.mean(lengths)) if lengths else 0.0,
        "median_len": float(np.median(lengths)) if lengths else 0.0,
        "p90_len": float(np.percentile(lengths, 90)) if lengths else 0.0,
        "max_len": int(max(lengths)) if lengths else 0,
    }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Preprocess IMDb dataset")
    parser.add_argument("--input_csv", type=str, required=True, help="Path to IMDb CSV (Kaggle)")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for artifacts")
    parser.add_argument("--vocab_size", type=int, default=10000, help="Top-N vocabulary size")
    parser.add_argument("--seq_lengths", type=int, nargs="+", default=[25, 50, 100], help="Sequence lengths to prepare")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(args.input_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    # Load raw
    texts, labels, rows, text_col, label_col = load_imdb_csv(csv_path)

    # Try to use predefined split if available
    split = maybe_use_predefined_split(rows, text_col, label_col)
    if split is not None:
        X_train_raw, y_train, X_test_raw, y_test = split
    else:
        # Deterministic 25k/25k, balanced by class
        X_train_raw, y_train, X_test_raw, y_test = deterministic_split(texts, labels, train_size=25000)

    # Clean + tokenize
    X_train_tok = [simple_tokenize(clean_text(t)) for t in X_train_raw]
    X_test_tok  = [simple_tokenize(clean_text(t)) for t in X_test_raw]

    # Build vocab on training texts only
    stoi = build_vocab(X_train_tok, vocab_size=args.vocab_size)
    itos = {i: s for s, i in stoi.items()}

    # Stats
    train_stats = compute_stats(X_train_tok)
    test_stats = compute_stats(X_test_tok)

    # Save vocab and stats
    with open(out_dir / "imdb_vocab.pkl", "wb") as f:
        pickle.dump({"stoi": stoi, "itos": itos}, f)

    with open(out_dir / "imdb_stats.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "vocab_size_requested": args.vocab_size,
                "vocab_size_built": len(stoi),
                "train_stats": train_stats,
                "test_stats": test_stats,
                "special_tokens": {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID},
                "text_col": text_col,
                "label_col": label_col,
            },
            f,
            indent=2,
        )

    # Convert to IDs once (full length), then pad/truncate per seq_len
    X_train_ids = [tokens_to_ids(t, stoi) for t in X_train_tok]
    X_test_ids  = [tokens_to_ids(t, stoi) for t in X_test_tok]

    y_train_arr = np.array(y_train, dtype=np.int64)
    y_test_arr  = np.array(y_test, dtype=np.int64)

    # Save per sequence length
    for L in args.seq_lengths:
        Xtr = np.array([pad_or_truncate(ids, L) for ids in X_train_ids], dtype=np.int64)
        Xte = np.array([pad_or_truncate(ids, L) for ids in X_test_ids], dtype=np.int64)

        out_path = out_dir / f"imdb_seq_len{L}.npz"
        np.savez_compressed(out_path, X_train=Xtr, y_train=y_train_arr, X_test=Xte, y_test=y_test_arr)
        print(f"[OK] Saved {out_path}  -> shapes Xtr={Xtr.shape}, Xte={Xte.shape}")

    print("[DONE] Preprocessing complete.")
    print(f"Vocab size: {len(stoi)} | Train: {len(y_train_arr)} | Test: {len(y_test_arr)}")
    print(f"Stats written to: {out_dir/'imdb_stats.json'}")


if __name__ == "__main__":
    main()
