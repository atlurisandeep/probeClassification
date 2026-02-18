#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List

from datasets import load_dataset


def to_int_label(x: float, threshold: float = 0.5) -> int:
    return 1 if float(x) >= threshold else 0


def dedupe_rows(rows: Iterable[Dict]) -> List[Dict]:
    seen = set()
    out: List[Dict] = []
    for r in rows:
        key = r["text"].strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def sample_list(rows: List[Dict], max_n: int, rng: random.Random) -> List[Dict]:
    if max_n <= 0 or len(rows) <= max_n:
        return rows
    return rng.sample(rows, max_n)


def load_tweet_eval_hate() -> Dict[str, List[Dict]]:
    ds = load_dataset("tweet_eval", "hate")
    out: Dict[str, List[Dict]] = {}
    for split in ["train", "validation", "test"]:
        rows = []
        for ex in ds[split]:
            rows.append(
                {
                    "text": ex["text"],
                    "hate": int(ex["label"]),
                    "violence": 0,
                    "source": "tweet_eval_hate",
                }
            )
        out[split] = dedupe_rows(rows)
    return out


def load_civil_comments(max_train: int, max_val: int, rng: random.Random) -> Dict[str, List[Dict]]:
    ds = load_dataset("google/civil_comments")
    out: Dict[str, List[Dict]] = {}

    mapping = {
        "train": ("train", max_train),
        "validation": ("validation", max_val),
    }

    for out_split, (src_split, max_n) in mapping.items():
        rows = []
        for ex in ds[src_split]:
            rows.append(
                {
                    "text": ex["text"],
                    "hate": to_int_label(ex["identity_attack"]),
                    "violence": to_int_label(ex["threat"]),
                    "source": "civil_comments",
                }
            )
        rows = dedupe_rows(rows)
        rows = sample_list(rows, max_n, rng)
        out[out_split] = rows

    return out


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def label_stats(rows: List[Dict]) -> Dict[str, float]:
    n = len(rows)
    hate_pos = sum(r["hate"] for r in rows)
    violence_pos = sum(r["violence"] for r in rows)
    both_pos = sum(1 for r in rows if r["hate"] == 1 and r["violence"] == 1)
    return {
        "n": n,
        "hate_pos": hate_pos,
        "hate_rate": hate_pos / n if n else 0.0,
        "violence_pos": violence_pos,
        "violence_rate": violence_pos / n if n else 0.0,
        "both_pos": both_pos,
        "both_rate": both_pos / n if n else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--max-civil-train", type=int, default=250000)
    parser.add_argument("--max-civil-val", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)

    tweet = load_tweet_eval_hate()
    civil = load_civil_comments(args.max_civil_train, args.max_civil_val, rng)

    train_rows = tweet["train"] + civil["train"]
    val_rows = tweet["validation"] + civil["validation"]

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_rows = dedupe_rows(train_rows)
    val_rows = dedupe_rows(val_rows)

    write_jsonl(out_dir / "train.jsonl", train_rows)
    write_jsonl(out_dir / "val.jsonl", val_rows)

    stats = {
        "train": label_stats(train_rows),
        "val": label_stats(val_rows),
        "sources": {
            "tweet_eval_train": len(tweet["train"]),
            "tweet_eval_validation": len(tweet["validation"]),
            "civil_train": len(civil["train"]),
            "civil_validation": len(civil["validation"]),
        },
    }

    with open(out_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))
    print(f"wrote {(out_dir / 'train.jsonl').resolve()}")
    print(f"wrote {(out_dir / 'val.jsonl').resolve()}")


if __name__ == "__main__":
    main()
