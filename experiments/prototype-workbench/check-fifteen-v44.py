"""Cross-track evidence check; CI success is not scientific promotion."""
import json,subprocess,sys,math
from pathlib import Path
root=Path(sys.argv[1]);rows=json.loads((root/"cycle-v50.json").read_text());by={r["track"]:r for r in rows}
assert len(rows)==len(by)==15
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"atlas","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g=by["genesis-eden"]["metrics"];k=by["kronos"]["metrics"];h=by["hestia"]["metrics"]
for stem in ("interleaved","paired","retention","broad"):
 assert 0<=g[stem+"_before"]<=g[stem+"_after"]<=g[stem+"_n"]
assert g["promotion"]==0 and g["seeds_gate_passed"]==2
assert k["confirmed"]==1 and k["old_online_confirmed"]==0
for split in ("confirmation","held"):
 assert k[split+"_errors"]==0 and 0<k[split+"_accepted"]<=k[split+"_n"]
 assert abs(k[split+"_upper"]-(1-.05**(1/k[split+"_accepted"])))<1e-12
assert k["strict_accepted"]==k["ashgrove_authorized_actions"]==h["ingestion_authorized"]==0
assert h["tests_passed"]==18 and h["tests_failed"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":len(mapping),"genesis_promotion":0,"kronos_online_confirmed":0,"authorized_actions":0,"hestia_ingestion":0,"independent_calibration_arithmetic":1}))
