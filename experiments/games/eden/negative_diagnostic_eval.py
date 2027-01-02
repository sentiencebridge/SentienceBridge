"""Negative/ambiguous diagnostic evaluator.

Evaluates frozen contrastive checkpoints on cases that should be abstained.
Records predictions, scores, margins, and abstention outcomes.
No training.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch

from text_extraction_v43 import Extract, vec
from roster_transfer_v44 import parse

OPERATION_MAP = {0: "start", 1: "change", 2: "observation"}

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_model(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = Extract()
    model.load_state_dict(payload["extractor"])
    model.eval()
    return model

def scores_for(model, text: str):
    with torch.no_grad():
        features = vec(text).unsqueeze(0)
        op_logits = model.op(features).squeeze(0)
        probs = torch.softmax(op_logits, dim=0)
    return {OPERATION_MAP[i]: float(probs[i]) for i in range(3)}

def top_two_margin(scores: dict) -> float:
    ordered = sorted(scores.values(), reverse=True)
    return ordered[0] - ordered[1]

def main(exp_dir: str, diagnostic_path: str, out_path: str):
    exp_dir = Path(exp_dir)
    diagnostic_path = Path(diagnostic_path)
    cases = json.loads(diagnostic_path.read_text())["cases"]
    dataset_hash = sha(diagnostic_path)

    results = []
    checkpoint_hashes = {}
    for seed in (3701, 3702):
        ckpt_path = next(exp_dir.rglob(f"v3-contrastive-{seed}.pt"))
        checkpoint_hashes[seed] = sha(ckpt_path)
        model = load_model(ckpt_path)
        for case in cases:
            text = case["text"]
            prediction = parse(model, text)
            scores = scores_for(model, text)
            pred_op = OPERATION_MAP[prediction[2]] if prediction is not None else None
            accepted = prediction is not None
            results.append({
                "seed": seed,
                "id": case["id"],
                "category": case["category"],
                "text": text,
                "expected_behavior": case["expected_behavior"],
                "accepted": accepted,
                "predicted_operation": pred_op,
                "scores": scores,
                "margin": top_two_margin(scores),
                "correct_abstention": not accepted,
            })

    summary = {
        "dataset_sha256": dataset_hash,
        "checkpoint_hashes": checkpoint_hashes,
        "results": results,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {len(results)} rows to {out_path}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
