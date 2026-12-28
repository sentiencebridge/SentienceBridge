"""Prepare a small reproducible TinyStories subset using official dataset splits.

Install: pip install datasets
This downloads only streamed records, not the full multi-GB dataset.
"""
import argparse
import hashlib
import json
from pathlib import Path

DATASET = "roneneldan/TinyStories"

def clean(text):
    return text.strip().replace("\r\n", "\n")

def collect(split, limit, excluded):
    from datasets import load_dataset
    result = []
    seen = set()
    for row in load_dataset(DATASET, split=split, streaming=True):
        story = clean(row["text"])
        digest = hashlib.sha256(story.encode("utf-8")).hexdigest()
        if not story or digest in excluded or digest in seen:
            continue
        result.append(story)
        seen.add(digest)
        if len(result) >= limit:
            break
    if len(result) != limit:
        raise RuntimeError(f"Only found {len(result)} distinct records in {split}")
    return result, seen

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-stories", type=int, default=2000)
    p.add_argument("--val-stories", type=int, default=200)
    p.add_argument("--output", default="genesis/data")
    a = p.parse_args()
    if a.train_stories < 1 or a.val_stories < 1:
        p.error("Story counts must be positive")
    dest = Path(a.output)
    dest.mkdir(parents=True, exist_ok=True)
    validation, val_hashes = collect("validation", a.val_stories, set())
    train, train_hashes = collect("train", a.train_stories, val_hashes)
    assert not (train_hashes & val_hashes)
    for filename, stories in (("train.txt", train), ("validation.txt", validation)):
        (dest / filename).write_text("\n\n".join(stories) + "\n", encoding="utf-8")
    manifest = {
        "source": DATASET,
        "source_license": "CDLA-Sharing-1.0",
        "train_split": "train",
        "validation_split": "validation",
        "train_stories": len(train),
        "validation_stories": len(validation),
        "selection": "first distinct stories in source streaming order; validation reserved before train selection",
        "deduplication": "exact SHA-256 of normalized story text, across splits",
        "limitation": "Exact-match deduplication does not detect near duplicates",
        "files_sha256": {
            name: hashlib.sha256((dest / name).read_bytes()).hexdigest()
            for name in ("train.txt", "validation.txt")
        }
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
