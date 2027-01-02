"""Held-out language-memory stress test for Eden V62c.
Evaluation only: no training, promotion, production, or champion mutation.
Tests lexical extraction, query parsing, pronoun focus/abstention, order sensitivity,
and contradictory records against frozen V39c/V43/V62c checkpoints.
"""
import sys, json, pathlib, hashlib, random
import torch
from torch.nn import functional as F
import ordered_episodes_v62c as v62
from interference_v39c import HardTrain
from text_extraction_v43 import Extract
from roster_transfer_v44 import parse, ROSTER
from text_routing_v42 import VALUES

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def one_model(root, pattern, cls):
    p = next(pathlib.Path(root).rglob(pattern))
    return p, cls, None

def load_models(v39root, v43root, v62root, seed):
    p39 = next(pathlib.Path(v39root).rglob(f"v39c-{seed}.pt"))
    p43 = next(pathlib.Path(v43root).rglob(f"v43-{seed}.pt"))
    p62 = next(pathlib.Path(v62root).rglob(f"v62-{seed}.pt"))
    hashes = [sha(p) for p in (p39, p43, p62)]
    base = HardTrain()
    base.load_state_dict(torch.load(p39, map_location="cpu", weights_only=True))
    base.eval()
    extractor = Extract()
    extractor.load_state_dict(torch.load(p43, map_location="cpu", weights_only=True)["extractor"])
    extractor.eval()
    ck = torch.load(p62, map_location="cpu", weights_only=True)
    focus = v62.Focus()
    focus.load_state_dict(ck["focus"])
    focus.eval()
    q0 = v62.Query()
    q0.load_state_dict(ck["query"])
    q60 = v62.Query60(q0)
    q60.load_state_dict(ck["query60"])
    q61 = v62.Query61(q60)
    q61.load_state_dict(ck["query61"])
    q62 = v62.Query62(q61)
    q62.load_state_dict(ck["query62"])
    q62.eval()
    return (base, extractor, focus, q62), (p39, p43, p62), hashes

def extraction_tests(extractor):
    known = {
      0: ["{e} started at {v}", "{e} arrived at {v}", "initial position of {e} is {v}"],
      1: ["{e} changed to {v}", "{e} transferred to {v}", "{e} updated to {v}"],
      2: ["{e} observed {v}", "{e} noticed {v}", "{e} saw {v}"]
    }
    novel = {
      0: ["At the outset, {e} was positioned in {v}", "The first record places {e} in {v}"],
      1: ["A later report places {e} in {v}", "The position for {e} became {v}"],
      2: ["A witness spotted {e} in {v}", "Someone documented seeing {e} in {v}"]
    }
    result = {}
    for label, groups in [("known_forms", known), ("heldout_paraphrases", novel)]:
        total = correct = rejected = 0
        by_op = {}
        for op, templates in groups.items():
            op_total = op_correct = 0
            for e in ROSTER:
                for value in VALUES:
                    for template in templates:
                        q = template.format(e=e, v=value)
                        pred = parse(extractor, q)
                        total += 1; op_total += 1
                        ok = pred is not None and pred == [ROSTER.index(e), VALUES.index(value), op]
                        correct += int(ok); op_correct += int(ok)
                        rejected += int(pred is None)
            by_op[str(op)] = {"correct": op_correct, "total": op_total}
        result[label] = {"correct": correct, "total": total,
                         "accuracy": correct / total if total else None,
                         "rejected": rejected, "by_operation": by_op}
    ambiguous = [
      "linden and maple changed to north",
      "linden changed from north to south",
      "unknown changed to north",
      "never linden changed to north",
      "linden changed to north according to one report and south according to another"
    ]
    rejected = [parse(extractor, q) is None for q in ambiguous]
    result["ambiguity_and_conflict_rejection"] = {
      "rejected": sum(rejected), "total": len(ambiguous),
      "cases": [{"text": q, "rejected": r} for q, r in zip(ambiguous, rejected)]
    }
    return result

def query_tests(qmodel):
    cues = [
      (0, "What was the first recorded position of {e}?"),
      (1, "What position is listed for {e} now?"),
      (2, "Was {e} moved to a different place?"),
      (3, "What location was recorded just before the latest change for {e}?"),
      (4, "What was the location of {e} two changes before the newest one?")
    ]
    explicit = []
    for expected_time, template in cues:
        for entity in ROSTER:
            pred = v62.query(qmodel, template.format(e=entity))
            explicit.append({"expected": [1, ROSTER.index(entity), expected_time],
                             "predicted": pred,
                             "correct": pred == [1, ROSTER.index(entity), expected_time]})
    pronouns = [
      (0, "Where was it originally?"),
      (1, "Where is it listed at present?"),
      (2, "Was it moved?"),
      (3, "Where was it immediately before the latest change?"),
      (4, "Where was it two changes before the newest one?")
    ]
    pronoun = []
    for expected_time, text in pronouns:
        pred = v62.query(qmodel, text)
        pronoun.append({"text": text, "expected_op": 2, "expected_time": expected_time,
                        "predicted": pred,
                        "correct": pred[0] == 2 and pred[2] == expected_time})
    return {
      "explicit_entity_queries": {"correct": sum(x["correct"] for x in explicit),
                                  "total": len(explicit), "cases": explicit},
      "pronoun_queries": {"correct": sum(x["correct"] for x in pronoun),
                          "total": len(pronoun), "cases": pronoun}
    }

def focus_tests(focus):
    cases = {
      "single_clear_antecedent": [[0, 2], [2, 0]],
      "two_competing_antecedents": [[0, 0], [0, 2], [2, 0]],
      "three_competing_antecedents": [[0, 0], [0, 1], [0, 2], [2, 0]]
    }
    out = {}
    for name, seq in cases.items():
        x = torch.tensor([seq], dtype=torch.long)
        logits = focus(x)[0, -1]
        probs = logits.softmax(-1)
        pred = int(logits.argmax())
        out[name] = {"prediction": ROSTER[pred],
                     "confidence": float(probs.max()),
                     "abstention_available": False}
    return out

@torch.no_grad()
def replay(base, events):
    h = torch.zeros(2, 16)
    for value, is_initial, is_change in events:
        z = torch.cat((F.one_hot(torch.tensor(value), 3).float(),
                       torch.tensor([is_initial, is_change], dtype=torch.float32)))
        candidate = base.cell(z[None, :].expand(2, -1), h)
        gate = (base.gate(z) > 0).float()[:, None]
        h = h + (candidate - h) * gate
    return [int(v) for v in base.read(h).argmax(-1)]

def order_and_conflict_tests(base):
    # Timestamped facts are intentionally presented out of chronological order.
    chronological = [(0,1,0), (1,0,1), (2,0,1)]  # t1=north, t2=south, t3=west
    shuffled = [(0,1,0), (2,0,1), (1,0,1)]       # t1, t3, t2
    sorted_read = replay(base, chronological)
    shuffled_read = replay(base, shuffled)
    # Two incompatible claims share the same timestamp; there is no justified winner.
    conflict_a = replay(base, [(0,1,0), (1,0,1), (2,0,1)])
    conflict_b = replay(base, [(0,1,0), (2,0,1), (1,0,1)])
    return {
      "out_of_order_history": {
        "expected_early_value": 0, "expected_latest_value": 2,
        "chronological_prediction": sorted_read,
        "shuffled_prediction": shuffled_read,
        "chronological_current_correct": sorted_read[1] == 2,
        "shuffled_current_correct": shuffled_read[1] == 2,
        "order_changed_prediction": sorted_read != shuffled_read
      },
      "same_timestamp_conflict": {
        "expected_behavior": "abstain_or_preserve_both_claims",
        "claim_order_a_prediction": conflict_a,
        "claim_order_b_prediction": conflict_b,
        "order_changed_prediction": conflict_a != conflict_b,
        "abstention_available": False
      }
    }

def main(v39root, v43root, v62root, outdir):
    torch.set_num_threads(2)
    out = pathlib.Path(outdir); out.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in (3701, 3702):
        (base, extractor, focus, qmodel), paths, hashes = load_models(v39root, v43root, v62root, seed)
        report = {
          "seed": seed,
          "extraction": extraction_tests(extractor),
          "query_parsing": query_tests(qmodel),
          "pronoun_ambiguity": focus_tests(focus),
          "history_order_and_conflicts": order_and_conflict_tests(base),
          "source_checkpoint_sha256": {p.name: h for p, h in zip(paths, hashes)},
          "authority": False,
          "caveat": "Controlled four-entity/three-value vocabulary, hashed lexical features and synthetic histories. Not open-domain natural-language understanding. Timestamp ordering and provenance are not native memory fields in this pipeline."
        }
        assert hashes == [sha(p) for p in paths], "A source checkpoint changed during evaluation"
        reports.append(report)
        print(json.dumps({"protocol":"eden-language-memory-stress-v1","seed":seed,
                          "extraction":report["extraction"],
                          "query_parsing":report["query_parsing"],
                          "pronoun_ambiguity":report["pronoun_ambiguity"],
                          "history_order_and_conflicts":report["history_order_and_conflicts"],
                          "source_unchanged":True,"authority":False}), flush=True)
    payload = {
      "protocol":"eden-language-memory-stress-v1",
      "date_utc":"2027-01-02",
      "seeds":[3701,3702],
      "reports":reports,
      "design":"Held-out language templates, ambiguous entity/value statements, pronoun antecedent ambiguity, timestamp-reordered histories, and same-timestamp conflicting records.",
      "limitations":"Synthetic benchmark; fixed roster and value vocabulary; lexical hashing; no open-world entity discovery, calibrated abstention, source provenance, or native timestamp-aware ordering."
    }
    (out/"eden-language-memory-stress-v1.json").write_text(json.dumps(payload, indent=2)+"\n")
if __name__ == "__main__":
    main(*sys.argv[1:])
