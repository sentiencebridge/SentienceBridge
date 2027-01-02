"""Eden evidence-ledger V1: isolated reference architecture and invariant tests.

This is NOT integrated into Eden and does not modify any checkpoint or production
memory. It tests a deterministic, provenance-preserving temporal evidence layer
against arrival-order overwrite behavior. It is a reference baseline, not evidence
of neural or language understanding.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from itertools import permutations
from pathlib import Path
import json

@dataclass(frozen=True)
class Evidence:
    entity: str
    attribute: str
    value: str
    event_time: int
    source: str
    statement_id: str

@dataclass(frozen=True)
class Resolution:
    status: str
    value: str | None
    event_time: int | None
    evidence: tuple[Evidence, ...]
    reason: str

def resolve(records: list[Evidence], entity: str, attribute: str) -> Resolution:
    """Resolve only the latest event-time slice; preserve ties and provenance."""
    relevant = [r for r in records if r.entity == entity and r.attribute == attribute]
    if not relevant:
        return Resolution("unknown", None, None, (), "no matching evidence")
    latest_time = max(r.event_time for r in relevant)
    latest = tuple(sorted(
        (r for r in relevant if r.event_time == latest_time),
        key=lambda r: (r.value, r.source, r.statement_id)
    ))
    values = sorted({r.value for r in latest})
    if len(values) > 1:
        return Resolution("conflict", None, latest_time, latest,
                          "incompatible claims share the latest event time")
    return Resolution("resolved", values[0], latest_time, latest,
                      "unique value at latest event time")

def resolve_pronoun(antecedents: list[str]) -> dict:
    unique = list(dict.fromkeys(antecedents))
    if len(unique) == 1:
        return {"status": "resolved", "entity": unique[0], "candidates": unique}
    if not unique:
        return {"status": "unknown", "entity": None, "candidates": []}
    return {"status": "abstain", "entity": None, "candidates": unique}

def arrival_order_baseline(records: list[Evidence]) -> str | None:
    """Approximate the old overwrite behavior: last ingested matching value wins."""
    value = None
    for r in records:
        value = r.value
    return value

def run():
    history = [
        Evidence("linden", "location", "north", 1, "session-A", "fact-1"),
        Evidence("linden", "location", "south", 2, "session-B", "fact-2"),
        Evidence("linden", "location", "west", 3, "session-C", "fact-3"),
    ]
    permutations_report = []
    for i, order in enumerate(permutations(history), 1):
        result = resolve(list(order), "linden", "location")
        permutations_report.append({
            "permutation": i,
            "resolved_value": result.value,
            "event_time": result.event_time,
            "status": result.status,
            "legacy_arrival_order_value": arrival_order_baseline(list(order)),
        })
    order_invariant = all(
        x["status"] == "resolved" and x["resolved_value"] == "west"
        for x in permutations_report
    )

    conflict = [
        Evidence("maple", "location", "north", 7, "session-X", "claim-X"),
        Evidence("maple", "location", "south", 7, "session-Y", "claim-Y"),
    ]
    conflict_permutations = []
    for order in permutations(conflict):
        r = resolve(list(order), "maple", "location")
        conflict_permutations.append({
            "status": r.status, "value": r.value, "event_time": r.event_time,
            "provenance": [asdict(x) for x in r.evidence]
        })
    conflict_invariant = all(
        x["status"] == "conflict" and x["value"] is None
        and len(x["provenance"]) == 2 for x in conflict_permutations
    )

    provenance = resolve(history, "linden", "location")
    correction = history + [
        Evidence("linden", "location", "east", 4, "owner-correction", "fact-4")
    ]
    corrected = resolve(correction, "linden", "location")
    pronouns = {
        "one_candidate": resolve_pronoun(["spruce"]),
        "two_candidates": resolve_pronoun(["spruce", "elm"]),
        "three_candidates": resolve_pronoun(["linden", "spruce", "elm"]),
        "no_candidate": resolve_pronoun([]),
    }
    pronoun_ok = (
        pronouns["one_candidate"]["status"] == "resolved"
        and pronouns["two_candidates"]["status"] == "abstain"
        and pronouns["three_candidates"]["status"] == "abstain"
        and pronouns["no_candidate"]["status"] == "unknown"
    )

    checks = {
        "timestamp_order_invariant_all_6_permutations": order_invariant,
        "same_time_conflict_preserved_all_2_permutations": conflict_invariant,
        "latest_fact_has_provenance": (
            provenance.status == "resolved" and
            len(provenance.evidence) == 1 and
            provenance.evidence[0].source == "session-C"
        ),
        "newer_correction_supersedes_older_fact": (
            corrected.status == "resolved" and corrected.value == "east"
            and corrected.event_time == 4
        ),
        "pronoun_abstention_policy": pronoun_ok,
    }
    report = {
        "protocol": "eden-memory-evidence-ledger-v1",
        "authority": False,
        "integration": False,
        "checkpoint_mutation": False,
        "production_mutation": False,
        "implementation_class": "deterministic reference layer; not neural learning",
        "checks": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
        "timestamp_permutations": permutations_report,
        "same_timestamp_conflict_permutations": conflict_permutations,
        "pronoun_resolution": pronouns,
        "latest_fact_provenance": [asdict(x) for x in provenance.evidence],
        "corrected_state": {
            "status": corrected.status, "value": corrected.value,
            "event_time": corrected.event_time,
            "provenance": [asdict(x) for x in corrected.evidence]
        },
        "interpretation": (
            "This validates reference-layer invariants on controlled records only. "
            "It does not show Eden can extract these records from natural language, "
            "calibrate confidence, or generalize to open-domain conversation."
        )
    }
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "eden-memory-evidence-ledger-v1.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))
    if not all(checks.values()):
        raise SystemExit("One or more evidence-ledger invariants failed.")

if __name__ == "__main__":
    run()
