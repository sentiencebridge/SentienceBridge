"""Train experimental extractors for the template-expansion-only ablation.

Uses the expanded forms from template_expansion_forms.py.
Produces separate checkpoints for seeds 3701 and 3702.
Does not modify frozen V43 checkpoints or any production artifacts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from text_extraction_v43 import Extract, vec
from text_routing_v42 import NAMES, VALUES
from template_expansion_forms import TRAINING_FORMS


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_training_data():
    rows = []
    for op, forms in enumerate(TRAINING_FORMS):
        for form in forms:
            for e in range(4):
                for v in range(3):
                    text = form.format(e=NAMES[e], v=VALUES[v])
                    rows.append((vec(text), op, e, v))
    features = torch.stack([r[0] for r in rows])
    labels = torch.tensor([r[1:] for r in rows])
    return features, labels


def train_one(seed: int, features, labels, out_dir: Path):
    torch.manual_seed(seed + 43)
    model = Extract()
    opt = torch.optim.AdamW(model.parameters(), lr=0.03)
    for _ in range(400):
        loss = sum(F.cross_entropy(z, labels[:, i]) for i, z in enumerate(model(features)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    path = out_dir / f"v3-template-exp-{seed}.pt"
    torch.save({"extractor": model.state_dict(), "seed": seed, "protocol": "template-expansion-only"}, path)
    return path, sha(path)


def main(output_dir: str):
    torch.set_num_threads(2)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    features, labels = build_training_data()
    results = []
    for seed in (3701, 3702):
        path, digest = train_one(seed, features, labels, out)
        results.append({"seed": seed, "checkpoint": path.name, "sha256": digest})
        print(json.dumps({"seed": seed, "checkpoint": str(path), "sha256": digest}), flush=True)
    (out / "template-expansion-checkpoints.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: template_expansion_train.py OUTPUT_DIR")
    main(sys.argv[1])
