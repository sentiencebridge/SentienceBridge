"""Validate pinned evidence, risk denominators and read-only action boundary."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);rows=json.loads((root/"cycle-v49.json").read_text());by={r["track"]:r for r in rows}
assert len(rows)==len(by)==14
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"atlas","genesis-eden":"language","neural-core":"memory","kronos":"kronos"}
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g=by["genesis-eden"]["metrics"];k=by["kronos"]["metrics"];i=by["integrated-reasoning"]["metrics"]
assert 0<=g["multi_champion_correct"]<g["multi_candidate_correct"]<=g["multi_n"]
assert g["new_correct"]<15
assert k["ashgrove_correct_destination"]<=k["ashgrove_valid_routes"]<=k["ashgrove_n"]
assert k["ashgrove_authorized_actions"]==k["strict_accepted"]==0
assert k["calibration_confirmed"]==0 and k["calibration_best_upper"]>.075
for prefix in ("fixed_",""):
 a=i[prefix+"held_accepted"];c=i[prefix+"held_correct"];n=i[prefix+"held_n"]
 assert 0<=c<=a<=n and abs((a-c)/a-i[prefix+"held_risk"])<1e-12
 assert i[prefix+"held_risk"]>.075
policy=json.loads((root/"genesis-champion.json").read_text())
assert policy["champion"]["version"]=="V23" and policy["candidates"][-1]["status"]=="not-promoted-vocabulary-regression"
print(json.dumps({"tracks":14,"verified_runtime_pins":len(mapping),"candidate_tradeoff_verified":1,"application_authorized_actions":0,"risk_replication_limit_verified":1}))
