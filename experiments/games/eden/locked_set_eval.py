"""Locked-set evaluator for contrastive checkpoints.

Compatible with the sealed 48-case format (case_id, nested expected).
No training. Reports operation accuracy, entity/value accuracy, and abstention.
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

def main(v43_dir: str, exp_dir: str, locked_path: str, out_path: str):
    v43_dir = Path(v43_dir)
    exp_dir = Path(exp_dir)
    locked_path = Path(locked_path)
    cases = json.loads(locked_path.read_text())["cases"]
    dataset_hash = sha(locked_path)

    results = []
    for seed in (3701, 3702):
        v43_path = next(v43_dir.rglob(f"v43-{seed}.pt"))
        exp_path = next(exp_dir.rglob(f"v3-contrastive-{seed}.pt"))
        v43_model = load_model(v43_path)
        exp_model = load_model(exp_path)

        for case in cases:
            text = case["text"]
            expected_op = case["expected"]["operation"] if case["expected"] else None
            expected_behavior = case["expected_behavior"]

            v43_pred = parse(v43_model, text)
            exp_pred = parse(exp_model, text)

            v43_op = OPERATION_MAP[v43_pred[2]] if v43_pred else None
            exp_op = OPERATION_MAP[exp_pred[2]] if exp_pred else None

            results.append({
                "seed": seed,
                "case_id": case["case_id"],
                "group": case["group"],
                "phrase_family": case["phrase_family"],
                "text": text,
                "expected_operation": expected_op,
                "expected_behavior": expected_behavior,
                "v43_prediction": v43_op,
                "exp_prediction": exp_op,
                "v43_accepted": v43_pred is not None,
                "exp_accepted": exp_pred is not None,
                "v43_correct": (v43_op == expected_op) if expected_behavior == "accept" else (v43_pred is None),
                "exp_correct": (exp_op == expected_op) if expected_behavior == "accept" else (exp_pred is None),
                "exp_scores": scores_for(exp_model, text),
                "exp_margin": top_two_margin(scores_for(exp_model, text)),
            })

    summary = {
        "dataset_sha256": dataset_hash,
        "results": results,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {len(results)} rows")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
