"""Evaluate template-expansion-only experimental checkpoints.

Reports per-head metrics on the original six diagnostics and the full locked 48-case set,
including negative cases, abstention precision/recall, and per-operation accuracy.
Read-only with respect to frozen V43.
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
OP_INDEX = {"start": 0, "change": 1, "observation": 2}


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


def evaluate_positive_rows(model, rows):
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
            "predicted_operation": OPERATION_MAP[pred_o],
        })
    return results


def evaluate_locked(model, cases):
    positive_results = []
    negative_results = []
    for case in cases:
        text = case["text"]
        prediction = parse(model, text)
        if case["group"] == "negative":
            accepted = prediction is not None
            negative_results.append({
                "case_id": case["case_id"],
                "parser_accepted": accepted,
                "correct_abstention": not accepted,
            })
        else:
            exp = case["expected"]
            exp_op = OP_INDEX[exp["operation"]]
            if prediction is None:
                positive_results.append({
                    "case_id": case["case_id"],
                    "group": case["group"],
                    "parser_accepted": False,
                    "exact": False,
                    "head_correct": {"operation": False, "entity": False, "value": False},
                })
            else:
                pred_e, pred_v, pred_o = prediction
                head_correct = {
                    "operation": pred_o == exp_op,
                    "entity": pred_e == ROSTER.index(exp["entity"]),
                    "value": pred_v == VALUES.index(exp["value"]),
                }
                positive_results.append({
                    "case_id": case["case_id"],
                    "group": case["group"],
                    "parser_accepted": True,
                    "exact": all(head_correct.values()),
                    "head_correct": head_correct,
                    "predicted_operation": OPERATION_MAP[pred_o],
                })
    return positive_results, negative_results


def summarize_positive(results):
    total = len(results)
    exact = sum(1 for r in results if r.get("exact"))
    heads = {}
    for name in ("operation", "entity", "value"):
        correct = sum(1 for r in results if r.get("head_correct", {}).get(name))
        heads[name] = {"correct": correct, "total": total}
    by_group = {}
    for group in ("start", "change", "observation"):
        group_results = [r for r in results if r.get("group") == group]
        if group_results:
            op_correct = sum(1 for r in group_results if r.get("head_correct", {}).get("operation"))
            by_group[group] = {"correct": op_correct, "total": len(group_results)}
    return {"total": total, "exact": exact, "heads": heads, "by_operation": by_group}


def summarize_negative(negative_results, positive_results):
    total_negative = len(negative_results)
    correct_abstentions = sum(1 for r in negative_results if r.get("correct_abstention"))
    false_acceptances = total_negative - correct_abstentions
    # All rejected cases = rejected negatives + rejected positives
    rejected_negatives = sum(1 for r in negative_results if not r.get("parser_accepted"))
    rejected_positives = sum(1 for r in positive_results if not r.get("parser_accepted"))
    all_rejected = rejected_negatives + rejected_positives
    # Precision: correctly rejected negatives / all rejected cases
    precision = correct_abstentions / all_rejected if all_rejected else None
    # Recall: correctly rejected negatives / all negative cases
    recall = correct_abstentions / total_negative if total_negative else None
    return {
        "total_negative": total_negative,
        "correct_abstentions": correct_abstentions,
        "false_acceptances": false_acceptances,
        "all_rejected_cases": all_rejected,
        "abstention_precision": precision,
        "abstention_recall": recall,
    }


def main(checkpoint_root: str, locked_path: str, output_path: str):
    torch.set_num_threads(2)
    root = Path(checkpoint_root)
    locked = json.loads(Path(locked_path).read_text())
    locked_sha = sha(Path(locked_path))

    reports = []
    for seed in (3701, 3702):
        model, path, before = load_experimental(root, seed)
        known = summarize_positive(evaluate_positive_rows(model, KNOWN))
        held = summarize_positive(evaluate_positive_rows(model, HELD_OUT))
        positive, negative = evaluate_locked(model, locked["cases"])
        locked_positive = summarize_positive(positive)
        locked_negative = summarize_negative(negative, positive)
        after = sha(path)
        reports.append({
            "seed": seed,
            "checkpoint": path.name,
            "checkpoint_unchanged": before == after,
            "known_set": known,
            "original_six_diagnostics": held,
            "locked_positive": locked_positive,
            "locked_negative": locked_negative,
        })

    result = {
        "protocol": "eden-v3-template-expansion-only-eval",
        "locked_set_sha256": locked_sha,
        "reports": reports,
        "scope": {"training": False, "rewrite_layer": False, "v43_modified": False},
        "abstention_definitions": {
            "precision": "correctly rejected negative cases / all rejected cases (positive and negative)",
            "recall": "correctly rejected negative cases / all negative cases",
        },
    }
    Path(output_path).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: template_expansion_eval.py CHECKPOINT_ROOT LOCKED_JSON OUTPUT_JSON")
    main(sys.argv[1], sys.argv[2], sys.argv[3])
