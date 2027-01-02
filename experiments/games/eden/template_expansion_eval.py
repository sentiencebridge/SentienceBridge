"""Evaluate template-expansion-only experimental checkpoints.

Reports per-head metrics on the original six diagnostics and the locked 48-case set.
Read-only with respect to frozen V43. Does not modify any production artifacts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch

from text_extraction_v43 import Extract
from roster_transfer_v44 import parse, ROSTER
from text_routing_v42 import VALUES
from eden_memory_evidence_ledger_v2 import KNOWN, HELD_OUT

OPERATION_MAP = {0: "start", 1: "change", 2: "observation"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_experimental(root: Path, seed: int):
    matches = list(root.rglob(f"v3-template-exp-{seed}.pt"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one experimental checkpoint for seed {seed}")
    path = matches[0]
    before = sha(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = Extract()
    model.load_state_dict(payload["extractor"])
    model.eval()
    return model, path, before


def evaluate_rows(model, rows):
    results = []
    for text, expected in rows:
        exp_entity, exp_value, exp_op = expected
        prediction = parse(model, text)
        if prediction is None:
            results.append({"text": text, "parser_accepted": False, "exact": False,
                            "head_correct": {"operation": False, "entity": False, "value": False}})
            continue
        pred_e, pred_v, pred_o = prediction
        head_correct = {
            "operation": pred_o == exp_op,
            "entity": pred_e == ROSTER.index(exp_entity),
            "value": pred_v == VALUES.index(exp_value),
        }
        results.append({
            "text": text,
            "parser_accepted": True,
            "exact": all(head_correct.values()),
            "head_correct": head_correct,
            "predicted": {
                "entity": ROSTER[pred_e],
                "value": VALUES[pred_v],
                "operation": OPERATION_MAP[pred_o],
            },
        })
    return results


def summarize(results):
    total = len(results)
    accepted = sum(1 for r in results if r["parser_accepted"])
    exact = sum(1 for r in results if r.get("exact"))
    heads = {}
    for name in ("operation", "entity", "value"):
        correct = sum(1 for r in results if r.get("head_correct", {}).get(name))
        heads[name] = {"correct": correct, "total": total}
    return {"total": total, "accepted": accepted, "exact": exact, "heads": heads}


def main(checkpoint_root: str, locked_path: str, output_path: str):
    torch.set_num_threads(2)
    root = Path(checkpoint_root)
    locked = json.loads(Path(locked_path).read_text())
    locked_sha = sha(Path(locked_path))

    reports = []
    for seed in (3701, 3702):
        model, path, before = load_experimental(root, seed)
        known = summarize(evaluate_rows(model, KNOWN))
        held = summarize(evaluate_rows(model, HELD_OUT))

        # Locked set positive cases only for this summary
        positive = [c for c in locked["cases"] if c["group"] != "negative"]
        locked_rows = [(c["text"], (c["expected"]["entity"], c["expected"]["value"],
                                   {"start": 0, "change": 1, "observation": 2}[c["expected"]["operation"]]))
                       for c in positive]
        locked_summary = summarize(evaluate_rows(model, locked_rows))

        after = sha(path)
        reports.append({
            "seed": seed,
            "checkpoint": path.name,
            "checkpoint_unchanged": before == after,
            "known_set": known,
            "original_six_diagnostics": held,
            "locked_positive": locked_summary,
        })

    result = {
        "protocol": "eden-v3-template-expansion-only-eval",
        "locked_set_sha256": locked_sha,
        "reports": reports,
        "scope": {"training": False, "rewrite_layer": False, "v43_modified": False},
    }
    Path(output_path).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: template_expansion_eval.py CHECKPOINT_ROOT LOCKED_JSON OUTPUT_JSON")
    main(sys.argv[1], sys.argv[2], sys.argv[3])
