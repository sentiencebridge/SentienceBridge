"""Deterministic, leakage-aware Genesis dialogue curriculum v2.

Synthetic examples test the training pipeline, not general intelligence.
No pretrained data or external services are used.
"""
import argparse
import json
import random
from pathlib import Path

TRAIN_NAMES = ["Ada", "Mira", "Nico", "Lena", "Omar", "Tara", "Jules", "Iris", "Kira", "Ravi", "Sana", "Theo"]
TEST_NAMES = ["Zora", "Bryn", "Tavi", "Esme"]
TRAIN_PATTERNS = [
    ("My name is {name}. What is my name?", "Your name is {name}."),
    ("Remember my name: {name}. What is my name?", "Your name is {name}."),
    ("I am called {name}. Who am I?", "You are {name}."),
]
TEST_PATTERNS = [
    ("Hello, I am {name}. Can you tell me my name?", "Your name is {name}."),
    ("Please recall this name: {name}. What name did I give?", "Your name is {name}."),
]
TRAIN_FACTS = [
    ("What is your name?", "My name is Genesis."),
    ("Who are you?", "I am Genesis, an experimental language model."),
    ("Are you human?", "No, I am a computer model."),
    ("What is one plus one?", "Two."),
    ("What is two plus two?", "Four."),
    ("What color is grass?", "Green."),
    ("Hello.", "Hello!"),
]
TEST_FACTS = [
    ("Tell me your name.", "My name is Genesis."),
    ("Are you a person?", "No, I am a computer model."),
    ("What is three plus three?", "Six."),
    ("What color is a clear sky?", "Blue."),
    ("Hi there.", "Hello!"),
]

def render(q, a):
    return f"Human: {q}\nGenesis: {a}\n<end>\n"

def build(seed):
    train = [render(q, a) for q, a in TRAIN_FACTS]
    test = [render(q, a) for q, a in TEST_FACTS]
    train += [render(q.format(name=n), a.format(name=n)) for n in TRAIN_NAMES for q, a in TRAIN_PATTERNS]
    test += [render(q.format(name=n), a.format(name=n)) for n in TEST_NAMES for q, a in TEST_PATTERNS]
    random.Random(seed).shuffle(train)
    random.Random(seed + 1).shuffle(test)
    assert set(train).isdisjoint(test), "Exact example leakage"
    return train, test

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = build(args.seed)
    (out / "train.txt").write_text("".join(train) * 100, encoding="utf-8")
    # Keep the held-out split separate from tokenizer training.
    (out / "validation.txt").write_text("".join(test), encoding="utf-8")
    (out / "heldout_probes.json").write_text(json.dumps([
        {"prompt": "Human: " + q + "\nGenesis:", "expected": a, "category": category}
        for category, pairs in (
            ("unseen_name_and_paraphrase", [(q.format(name=n), a.format(name=n)) for n in TEST_NAMES for q, a in TEST_PATTERNS]),
            ("unseen_question", TEST_FACTS),
        )
        for q, a in pairs
    ], indent=2) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "seed": args.seed,
        "training_names": TRAIN_NAMES,
        "heldout_names": TEST_NAMES,
        "train_unique_examples": len(train),
        "heldout_unique_examples": len(test),
        "caveat": "Tiny synthetic corpus. Exact split separation does not prove semantic generalization; some facts are intentionally absent from training."
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
