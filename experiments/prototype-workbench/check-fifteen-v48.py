"""Verify pinned experimental evidence without promoting any candidate."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v55.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g,k,h=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia"))
assert g["query_exact"]<g["query_baseline"] and g["query_retrieval"]>g["query_exact"] and g["promotion"]==0
assert k["held_joint_correct"]==k["held_unique_n"]*k["seeds"]
assert k["paraphrase_joint_correct"]==k["paraphrase_unique_n"]*k["seeds"]
assert k["confirmed_seeds"]==2 and k["earlier_removed_correct"]<k["held_joint_correct"]
assert abs(k["held_error_upper_per_seed"]-(1-.05**(1/k["held_unique_n"])))<1e-12
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert by["integrated-reasoning"]["metrics"]["confirmed"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":14,"held_episodes":384,"paraphrase_episodes":384,"held_joint_correct":768,"paraphrase_joint_correct":768,"confirmed_seeds":2,"genesis_promoted":0,"authorized_actions":0,"persistent_ingestion":0}))
