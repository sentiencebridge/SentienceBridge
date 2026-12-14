"""Check pinned outcomes and preserve differing benchmark scopes."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);rows=json.loads((root/"cycle-v48.json").read_text());by={r["track"]:r for r in rows}
assert len(rows)==len(by)==14
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"atlas","genesis-eden":"language","neural-core":"memory","kronos":"kronos"}
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g=by["genesis-eden"]["metrics"];k=by["kronos"]["metrics"];i=by["integrated-reasoning"]["metrics"]
assert g["candidate_correct"]==58 and g["old_candidate_correct"]<g["old_champion_correct"]
assert k["strict_accepted"]==0 and k["hybrid_correct"]>k["neural_correct"]
assert i["confirmed"]==1 and i["held_correct"]<=i["held_accepted"]<=i["held_n"]
assert abs((i["held_accepted"]-i["held_correct"])/i["held_accepted"]-i["held_risk"])<1e-12
assert i["verified_blend_brier"]>i["replay32_brier"]
policy=json.loads((root/"genesis-champion.json").read_text())
assert policy["champion"]["version"]=="V23" and policy["independent_audits"][-1]["decision"]=="retain-V23"
print(json.dumps({"tracks":14,"verified_runtime_pins":len(mapping),"risk_arithmetic_verified":1,"candidate_not_promoted":1,"kronos_abstention_preserved":1}))
