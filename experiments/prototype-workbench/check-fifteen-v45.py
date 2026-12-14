"""Validate actual pinned commits and preserve experimental limits."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v52.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"atlas","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g,k,h=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia"))
assert g["retention_after"]==g["retention_n"]==84 and g["seeds_gate_passed"]==1 and g["promotion"]==0
assert k["retrieval_correct"]==k["eden_correct"]==k["future_excluded"]==k["events"]==512
assert k["shift_accepted"]==sum(k[s+"_accepted"] for s in ("cleaner","moderate","severe"))==346
assert k["shift_errors"]==0
for label in ("cleaner","moderate","severe"):
 assert abs(k[label+"_upper"]-(1-.05**(1/k[label+"_accepted"])))<1e-12
assert k["online_confirmed"]==k["strict_accepted"]==k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert by["integrated-reasoning"]["metrics"]["confirmed"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":14,"experience_events":512,"shift_accepted":346,"shift_errors":0,"online_confirmed":0,"authorized_actions":0,"persistent_ingestion":0}))
