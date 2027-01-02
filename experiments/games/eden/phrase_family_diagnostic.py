"""Phrase-family diagnostic for Eden V3 decision-boundary analysis.

Evaluates frozen V43 and template-expansion checkpoints on a separate diagnostic set.
Records full operation-class scores, top-two margin, and agreement.
No training. Locked set is not used.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

from text_extraction_v43 import Extract
from roster_transfer_v44 import parse

OPERATION_MAP = {0: "start", 1: "change", 2: "observation"}

def load_model(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = Extract()
    model.load_state_dict(payload["extractor"])
    model.eval()
    return model

def scores_for(model, text: str):
    with torch.no_grad():
        op_logits = model.op(model.embed(text)).squeeze(0)
        probs = torch.softmax(op_logits, dim=0)
    return {OPERATION_MAP[i]: float(probs[i]) for i in range(3)}

def top_two_margin(scores: dict) -> float:
    ordered = sorted(scores.values(), reverse=True)
    return ordered[0] - ordered[1]

def main(v43_dir: str, exp_dir: str, diagnostic_path: str, out_path: str):
    v43_dir = Path(v43_dir)
    exp_dir = Path(exp_dir)
    cases = json.loads(Path(diagnostic_path).read_text())["cases"]

    results = []
    for seed in (3701, 3702):
        v43 = load_model(next(v43_dir.rglob(f"v43-{seed}.pt")))
        exp = load_model(next(exp_dir.rglob(f"v3-template-exp-{seed}.pt")))
        for case in cases:
            text = case["text"]
            expected = case["expected"]
            v43_scores = scores_for(v43, text)
            exp_scores = scores_for(exp, text)
            v43_pred = max(v43_scores, key=v43_scores.get)
            exp_pred = max(exp_scores, key=exp_scores.get)
            results.append({
                "seed": seed,
                "id": case["id"],
                "family": case["family"],
                "text": text,
                "expected": expected,
                "v43_prediction": v43_pred,
                "v43_scores": v43_scores,
                "v43_margin": top_two_margin(v43_scores),
                "exp_prediction": exp_pred,
                "exp_scores": exp_scores,
                "exp_margin": top_two_margin(exp_scores),
                "models_agree": v43_pred == exp_pred,
                "v43_correct": v43_pred == expected,
                "exp_correct": exp_pred == expected,
            })

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"results": results}, indent=2) + "\n")
    print(f"Wrote {len(results)} diagnostic rows to {out_path}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
