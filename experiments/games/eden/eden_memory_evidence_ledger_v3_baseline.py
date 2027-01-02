"""Eden Evidence Ledger V3 baseline: frozen V43 extraction diagnostics only.

Runs the original V2 known and six-paraphrase diagnostic sets against the
unchanged V43 extractor checkpoints for seeds 3701 and 3702. Reports each
sentence's prediction, parser acceptance, and operation/entity/value metrics.
No training, rewriting, ledger changes, checkpoint writes, or production access.

The six V2 paraphrases are explicitly development diagnostics, not a future
independent test set. A new locked test set must be created before V3 tuning.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch

from text_extraction_v43 import Extract
from roster_transfer_v44 import parse
from text_routing_v42 import VALUES
from eden_memory_evidence_ledger_v2 import KNOWN, HELD_OUT


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_extractor(root: Path, seed: int):
    matches = list(root.rglob(f"v43-{seed}.pt"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one frozen V43 checkpoint for seed {seed}; "
            f"found {len(matches)}"
        )
    path = matches[0]
    before = sha(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = Extract()
    model.load_state_dict(payload["extractor"])
    model.eval()
    return model, path, before


def score_set(model, rows):
    details = []
    totals = {"operation": 0, "entity": 0, "value": 0}
    accepted_correct = {"operation": 0, "entity": 0, "value": 0}
    accepted = 0
    exact = 0

    for text, expected in rows:
        expected_entity, expected_value, expected_operation = expected
        expected_indices = {
            "entity": expected_entity,
            "value": VALUES.index(expected_value),
            "operation": expected_operation,
        }

        prediction = parse(model, text)
        if prediction is None:
            details.append({
                "text": text,
                "expected": {
                    "entity": expected_entity,
                    "value": expected_value,
                    "operation": expected_operation,
                },
                "parser_accepted": False,
                "predicted": None,
                "head_correct": {
                    "operation": False, "entity": False, "value": False
                },
                "exact": False,
            })
            continue

        accepted += 1
        predicted_entity, predicted_value, predicted_operation = prediction
        predicted_indices = {
            "entity": predicted_entity,
            "value": predicted_value,
            "operation": predicted_operation,
        }
        head_correct = {
            name: predicted_indices[name] == expected_indices[name]
            for name in ("operation", "entity", "value")
        }
        for name, correct in head_correct.items():
            totals[name] += 1
            accepted_correct[name] += int(correct)

        is_exact = all(head_correct.values())
        exact += int(is_exact)
        details.append({
            "text": text,
            "expected": {
                "entity": expected_entity,
                "value": expected_value,
                "operation": expected_operation,
            },
            "parser_accepted": True,
            "predicted": {
                "entity": predicted_entity,
                "value": VALUES[predicted_value],
                "operation": predicted_operation,
            },
            "head_correct": head_correct,
            "exact": is_exact,
        })

    total = len(rows)
    # Accepted-only accuracy diagnoses the neural heads after the parser gate.
    # All-input accuracy counts parser rejection as incorrect extraction.
    head_metrics = {}
    for name in ("operation", "entity", "value"):
        head_metrics[name] = {
            "correct_accepted": accepted_correct[name],
            "accepted_denominator": accepted,
            "accepted_only_accuracy": (
                accepted_correct[name] / accepted if accepted else None
            ),
            "correct_all_inputs": accepted_correct[name],
            "all_input_denominator": total,
            "all_input_accuracy": accepted_correct[name] / total if total else None,
        }

    return {
        "total": total,
        "parser_accepted": accepted,
        "parser_rejected": total - accepted,
        "parser_acceptance_rate": accepted / total if total else None,
        "exact_correct": exact,
        "exact_accuracy": exact / total if total else None,
        "head_metrics": head_metrics,
        "cases": details,
    }


def main(checkpoint_root: str, output_path: str):
    torch.set_num_threads(2)
    root = Path(checkpoint_root)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    reports = []
    for seed in (3701, 3702):
        model, checkpoint_path, before = load_extractor(root, seed)
        known = score_set(model, KNOWN)
        held_out = score_set(model, HELD_OUT)
        after = sha(checkpoint_path)
        if before != after:
            raise SystemExit(f"Frozen V43 checkpoint changed for seed {seed}")

        reports.append({
            "seed": seed,
            "known_set": known,
            "original_six_paraphrases_development_diagnostic": held_out,
            "checkpoint": checkpoint_path.name,
            "checkpoint_sha256_before": before,
            "checkpoint_sha256_after": after,
            "checkpoint_unchanged": before == after,
        })

    result = {
        "protocol": "eden-memory-evidence-ledger-v3-baseline",
        "mode": "read-only evaluation; no training or rewrite layer",
        "seeds": [3701, 3702],
        "reports": reports,
        "test_set_warning": (
            "The original six V2 paraphrases are development diagnostics. "
            "They must not be represented as an untouched held-out test after "
            "they have informed V3 changes. Create and lock a fresh phrase-family "
            "test set before tuning."
        ),
        "scope": {
            "ledger_executed": False,
            "training": False,
            "rewrite_layer": False,
            "checkpoint_mutation": False,
            "production_mutation": False,
            "authority": False,
        },
        "limitations": [
            "Fixed four-entity roster and three-value vocabulary.",
            "Parser acceptance is deterministic; accepted text is then scored by the frozen neural heads.",
            "Head metrics among accepted inputs isolate prediction quality after the parser gate; all-input metrics count parser rejection as failure.",
            "No confidence calibration or open-world entity discovery is evaluated.",
        ],
    }
    output.write_text(json.dumps(result, indent=2) + "\\n")
    print(json.dumps({
        "protocol": result["protocol"],
        "output": str(output),
        "seeds": [
            {
                "seed": r["seed"],
                "known": {
                    "accepted": r["known_set"]["parser_accepted"],
                    "exact": r["known_set"]["exact_correct"],
                    "total": r["known_set"]["total"],
                    "heads": r["known_set"]["head_metrics"],
                },
                "original_six_paraphrases": {
                    "accepted": r["original_six_paraphrases_development_diagnostic"]["parser_accepted"],
                    "exact": r["original_six_paraphrases_development_diagnostic"]["exact_correct"],
                    "total": r["original_six_paraphrases_development_diagnostic"]["total"],
                    "heads": r["original_six_paraphrases_development_diagnostic"]["head_metrics"],
                },
                "checkpoint_unchanged": r["checkpoint_unchanged"],
            }
            for r in reports
        ],
        "ledger_executed": False,
        "training": False,
        "production_mutation": False,
    }, indent=2), flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: baseline.py CHECKPOINT_ROOT OUTPUT_JSON"
        )
    main(sys.argv[1], sys.argv[2])
