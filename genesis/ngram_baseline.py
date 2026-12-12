"""Reproducible byte n-gram baseline for Genesis; no pretrained models."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

def train_counts(data, order):
    counts = [defaultdict(Counter) for _ in range(order)]
    for i, value in enumerate(data):
        for k in range(min(order - 1, i) + 1):
            counts[k][data[i-k:i]][value] += 1
    return counts

def evaluate(train, validation, order=4, alpha=0.1, max_bytes=8192):
    if order < 1 or alpha <= 0 or max_bytes < 1:
        raise ValueError("Invalid baseline configuration")
    counts = train_counts(train, order)
    length = min(len(validation), max_bytes)
    if not length:
        raise ValueError("Empty validation set")
    nll = 0.0
    for i in range(length):
        symbol = validation[i]
        # Longest observed prefix; fall back to shorter history.
        for k in range(min(order - 1, i), -1, -1):
            history = validation[i-k:i]
            c = counts[k].get(history)
            if c:
                break
        total = sum(c.values()) if c else 0
        hits = c[symbol] if c else 0
        nll -= math.log((hits + alpha) / (total + alpha * 256))
    nats = nll / length
    return {"order":order, "alpha":alpha, "bits_per_byte":nats/math.log(2),
            "nats_per_byte":nats, "evaluated_bytes":length,
            "validation_sha256":hashlib.sha256(validation).hexdigest(),
            "evaluation":"add-alpha smoothed longest-seen byte n-gram backoff"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--validation", required=True)
    p.add_argument("--order", type=int, default=4)
    p.add_argument("--max-bytes", type=int, default=8192)
    p.add_argument("--out")
    args = p.parse_args()
    result = evaluate(Path(args.train).read_bytes(), Path(args.validation).read_bytes(),
                      order=args.order, max_bytes=args.max_bytes)
    output = json.dumps(result, indent=2)
    print(output)
    if args.out:
        Path(args.out).write_text(output+"\n")

if __name__ == "__main__":
    main()
