"""Eden Evidence Ledger V2: frozen neural extraction -> evidence resolution.

Evaluation only. Loads frozen V43 extractor artifacts, passes real parser predictions
into the V1 evidence ledger, and reports extraction failures separately from ledger
invariants. Event time and source are explicit fixture metadata, not neural predictions.
No training, checkpoint promotion, production access, or memory writes.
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
from eden_memory_evidence_ledger_v1 import Evidence, resolve

KNOWN = [
    ("linden started at north", ("linden", "north", 0)),
    ("maple changed to south", ("maple", "south", 1)),
    ("spruce observed west", ("spruce", "west", 2)),
    ("elm arrived at west", ("elm", "west", 0)),
    ("linden transferred to south", ("linden", "south", 1)),
    ("maple noticed north", ("maple", "north", 2)),
]
HELD_OUT = [
    ("the first record places linden in north", ("linden", "north", 0)),
    ("a later report places maple in south", ("maple", "south", 1)),
    ("a witness spotted spruce in west", ("spruce", "west", 2)),
    ("the position for elm became north", ("elm", "north", 1)),
    ("initially linden was positioned in south", ("linden", "south", 0)),
    ("someone documented seeing maple in west", ("maple", "west", 2)),
]

# Shuffled arrival order. The timestamps and source IDs are supplied metadata.
TEMPORAL_CASES = [
    {"text": "linden changed to west", "event_time": 30, "source": "session-C", "statement_id": "l3"},
    {"text": "linden started at north", "event_time": 10, "source": "session-A", "statement_id": "l1"},
    {"text": "linden changed to south", "event_time": 20, "source": "session-B", "statement_id": "l2"},
]
CONFLICT_CASES = [
    {"text": "maple changed to north", "event_time": 70, "source": "session-X", "statement_id": "mx"},
    {"text": "maple changed to south", "event_time": 70, "source": "session-Y", "statement_id": "my"},
]

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_extractor(root: Path, seed: int):
    matches = list(root.rglob(f"v43-{seed}.pt"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one V43 checkpoint for seed {seed}; found {len(matches)}")
    path = matches[0]
    before = sha(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = Extract()
    model.load_state_dict(checkpoint["extractor"])
    model.eval()
    return model, path, before

def extract_one(model, text):
    prediction = parse(model, text)
    if prediction is None:
        return None
    entity_i, value_i, operation_i = prediction
    return {
        "entity": ROSTER[entity_i],
        "attribute": "location",
        "value": VALUES[value_i],
        "operation": operation_i,
    }

def score_language_set(model, rows):
    details = []
    correct = 0
    for text, expected in rows:
        actual = extract_one(model, text)
        expected_obj = {"entity": expected[0], "value": expected[1], "operation": expected[2]}
        ok = actual is not None and actual == expected_obj
        correct += int(ok)
        details.append({"text": text, "expected": expected_obj, "predicted": actual, "exact": ok})
    return {"correct": correct, "total": len(rows), "accuracy": correct / len(rows), "cases": details}

def run_pipeline(model, rows):
    accepted, rejected = [], []
    for row in rows:
        pred = extract_one(model, row["text"])
        if pred is None:
            rejected.append({"text": row["text"], "source": row["source"], "reason": "extractor/parser abstained"})
            continue
        accepted.append(Evidence(
            entity=pred["entity"], attribute=pred["attribute"], value=pred["value"],
            event_time=row["event_time"], source=row["source"], statement_id=row["statement_id"]
        ))
    return accepted, rejected

def evaluate(model, seed, checkpoint_path, checkpoint_sha):
    known = score_language_set(model, KNOWN)
    held_out = score_language_set(model, HELD_OUT)

    temporal, temporal_rejected = run_pipeline(model, TEMPORAL_CASES)
    temporal_result = resolve(temporal, "linden", "location")
    temporal_ok = temporal_result.status == "resolved" and temporal_result.value == "west" and temporal_result.event_time == 30
    temporal_sources = sorted(e.source for e in temporal_result.evidence)

    conflict, conflict_rejected = run_pipeline(model, CONFLICT_CASES)
    conflict_result = resolve(conflict, "maple", "location")
    conflict_ok = (
        conflict_result.status == "conflict" and conflict_result.value is None
        and len(conflict_result.evidence) == 2
    )
    conflict_sources = sorted(e.source for e in conflict_result.evidence)

    checks = {
        "temporal_pipeline_latest_event_wins": temporal_ok,
        "temporal_pipeline_retains_source_provenance": temporal_sources == ["session-C"],
        "same_time_pipeline_conflict_is_preserved": conflict_ok,
        "same_time_pipeline_retains_both_sources": conflict_sources == ["session-X", "session-Y"],
        "checkpoint_unchanged": sha(checkpoint_path) == checkpoint_sha,
    }
    return {
        "seed": seed,
        "known_language_extraction": known,
        "held_out_language_extraction": held_out,
        "temporal_pipeline": {
            "input_order": [x["statement_id"] for x in TEMPORAL_CASES],
            "accepted": len(temporal), "rejected": temporal_rejected,
            "resolution": {
                "status": temporal_result.status, "value": temporal_result.value,
                "event_time": temporal_result.event_time,
                "evidence": [e.__dict__ for e in temporal_result.evidence],
            },
        },
        "same_timestamp_conflict_pipeline": {
            "accepted": len(conflict), "rejected": conflict_rejected,
            "resolution": {
                "status": conflict_result.status, "value": conflict_result.value,
                "event_time": conflict_result.event_time,
                "evidence": [e.__dict__ for e in conflict_result.evidence],
            },
        },
        "checks": checks,
        "passed": sum(checks.values()),
        "total_checks": len(checks),
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256_before": checkpoint_sha,
        "checkpoint_sha256_after": sha(checkpoint_path),
        "authority": False,
        "training": False,
        "production_mutation": False,
        "caveats": [
            "V43 extractor is frozen and uses a supplied four-entity roster and three-value vocabulary.",
            "The parser deterministically binds roster names; this is not open-world entity discovery.",
            "Event timestamps and source IDs are fixture metadata, not inferred by the neural model.",
            "Operation labels are model predictions; ledger conflict and temporal rules are deterministic.",
            "This does not establish open-domain language understanding, calibrated confidence, or autonomous continual learning."
        ],
    }

def main(checkpoint_root: str, output_dir: str):
    torch.set_num_threads(2)
    root = Path(checkpoint_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in (3701, 3702):
        model, checkpoint_path, before = load_extractor(root, seed)
        report = evaluate(model, seed, checkpoint_path, before)
        reports.append(report)
        print(json.dumps({
            "seed": seed,
            "known_exact": f"{report['known_language_extraction']['correct']}/{report['known_language_extraction']['total']}",
            "held_out_exact": f"{report['held_out_language_extraction']['correct']}/{report['held_out_language_extraction']['total']}",
            "checks": report["checks"],
            "authority": False,
        }), flush=True)
        if not all(report["checks"].values()):
            raise SystemExit(f"V2 integration invariant failed for seed {seed}: {report['checks']}")
    payload = {
        "protocol": "eden-memory-evidence-ledger-v2-neural-integration",
        "seeds": [3701, 3702],
        "reports": reports,
        "interpretation": "The language metrics measure frozen V43 extraction. Pipeline checks measure whether its predictions, when accepted, are passed through the deterministic evidence ledger with supplied time/source metadata. These are separate capabilities.",
    }
    (out / "eden-memory-evidence-ledger-v2.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "protocol": payload["protocol"],
        "per_seed": [{
            "seed": r["seed"], "known": r["known_language_extraction"]["accuracy"],
            "held_out": r["held_out_language_extraction"]["accuracy"],
            "checks_passed": r["passed"], "checks_total": r["total_checks"],
        } for r in reports],
    }, indent=2), flush=True)

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: script.py CHECKPOINT_ROOT OUTPUT_DIR")
    main(sys.argv[1], sys.argv[2])

# V2 integration test; CPU-only, evaluation-only.
