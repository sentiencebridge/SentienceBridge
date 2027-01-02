"""Eden Evidence Ledger V3 locked phrase-family evaluation.

Read-only. Loads the sealed 48-case set and the frozen V43 extractor.
Reports per-head accuracy and abstention metrics. Does not train, rewrite,
or modify any checkpoint.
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

OPERATION_MAP = {0: "start", 1: "change", 2: "observation"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_extractor(root: Path, seed: int):
    matches = list(root.rglob(f"v43-{seed}.pt"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one V43 checkpoint for seed {seed}")
    path = matches[0]
    before = sha(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = Extract()
    model.load_state_dict(payload["extractor"])
    model.eval()
    return model, path, before


def evaluate_case(model, case):
    text = case["text"]
    prediction = parse(model, text)
    expected_behavior = case["expected_behavior"]

    if expected_behavior == "abstain":
        accepted = prediction is not None
        return {
            "case_id": case["case_id"],
            "group": case["group"],
            "phrase_family": case["phrase_family"],
            "parser_accepted": accepted,
            "correct_abstention": not accepted,
            "predicted": None if not accepted else {
                "entity": ROSTER[prediction[0]] if prediction else None,
                "value": VALUES[prediction[1]] if prediction else None,
                "operation": OPERATION_MAP.get(prediction[2]) if prediction else None,
            },
        }

    # accept cases
    if prediction is None:
        return {
            "case_id": case["case_id"],
            "group": case["group"],
            "phrase_family": case["phrase_family"],
            "parser_accepted": False,
            "exact": False,
            "head_correct": {"operation": False, "entity": False, "value": False},
            "predicted": None,
        }

    pred_entity_idx, pred_value_idx, pred_op_idx = prediction
    exp = case["expected"]
    exp_entity_idx = ROSTER.index(exp["entity"])
    exp_value_idx = VALUES.index(exp["value"])
    exp_op_idx = {"start": 0, "change": 1, "observation": 2}[exp["operation"]]

    head_correct = {
        "operation": pred_op_idx == exp_op_idx,
        "entity": pred_entity_idx == exp_entity_idx,
        "value": pred_value_idx == exp_value_idx,
    }
    return {
        "case_id": case["case_id"],
        "group": case["group"],
        "phrase_family": case["phrase_family"],
        "parser_accepted": True,
        "exact": all(head_correct.values()),
        "head_correct": head_correct,
        "predicted": {
            "entity": ROSTER[pred_entity_idx],
            "value": VALUES[pred_value_idx],
            "operation": OPERATION_MAP[pred_op_idx],
        },
    }


def main(checkpoint_root: str, test_path: str, output_path: str):
    torch.set_num_threads(2)
    root = Path(checkpoint_root)
    test_file = Path(test_path)
    test_sha = sha(test_file)
    data = json.loads(test_file.read_text())
    cases = data["cases"]

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    reports = []
    for seed in (3701, 3702):
        model, checkpoint_path, before = load_extractor(root, seed)
        results = [evaluate_case(model, c) for c in cases]
        after = sha(checkpoint_path)
        if before != after:
            raise SystemExit(f"Checkpoint changed for seed {seed}")

        accept_cases = [r for r in results if r.get("group") != "negative"]
        negative_cases = [r for r in results if r.get("group") == "negative"]

        def head_acc(name):
            correct = sum(1 for r in accept_cases if r.get("head_correct", {}).get(name))
            return correct, len(accept_cases)

        op_c, op_t = head_acc("operation")
        ent_c, ent_t = head_acc("entity")
        val_c, val_t = head_acc("value")
        exact = sum(1 for r in accept_cases if r.get("exact"))
        abstain_correct = sum(1 for r in negative_cases if r.get("correct_abstention"))

        reports.append({
            "seed": seed,
            "checkpoint": checkpoint_path.name,
            "checkpoint_unchanged": before == after,
            "accept_group": {
                "total": len(accept_cases),
                "exact": exact,
                "operation": {"correct": op_c, "total": op_t},
                "entity": {"correct": ent_c, "total": ent_t},
                "value": {"correct": val_c, "total": val_t},
            },
            "negative_group": {
                "total": len(negative_cases),
                "correct_abstentions": abstain_correct,
            },
            "cases": results,
        })

    result = {
        "protocol": "eden-memory-evidence-ledger-v3-locked-eval",
        "test_set_sha256": test_sha,
        "seeds": [3701, 3702],
        "reports": reports,
        "scope": {
            "training": False,
            "rewrite_layer": False,
            "ledger_executed": False,
            "checkpoint_mutation": False,
            "production_mutation": False,
        },
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "protocol": result["protocol"],
        "test_set_sha256": test_sha,
        "seeds": [
            {
                "seed": r["seed"],
                "accept_exact": f"{r['accept_group']['exact']}/{r['accept_group']['total']}",
                "operation": f"{r['accept_group']['operation']['correct']}/{r['accept_group']['operation']['total']}",
                "entity": f"{r['accept_group']['entity']['correct']}/{r['accept_group']['entity']['total']}",
                "value": f"{r['accept_group']['value']['correct']}/{r['accept_group']['value']['total']}",
                "abstentions": f"{r['negative_group']['correct_abstentions']}/{r['negative_group']['total']}",
                "checkpoint_unchanged": r["checkpoint_unchanged"],
            }
            for r in reports
        ],
    }, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: locked_eval.py CHECKPOINT_ROOT TEST_JSON OUTPUT_JSON")
    main(sys.argv[1], sys.argv[2], sys.argv[3])
