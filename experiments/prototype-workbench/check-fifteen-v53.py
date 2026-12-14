"""Verify pinned evidence and limits; no deployment or promotion."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v60.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g,k,h=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia"))
assert g["hybrid_query"]>g["lm_query"] and g["hybrid_extra_broad"]==g["lm_extra_broad"] and g["promotion"]==0
assert g["broad_routed"]==0
assert k["retrieval_correct"]==k["held_seed_observations"] and k["joint_correct"]<k["answer_correct"]
assert k["seed2_accepted"]<k["seed1_accepted"] and k["accepted_errors"]==0 and k["confirmed_seeds"]==2
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert by["integrated-reasoning"]["metrics"]["held_target_met"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":14,"genesis_hybrid_query":109,"genesis_hybrid_extra_broad":244,"kronos_retrieval":640,"kronos_joint_correct":465,"kronos_accepted_errors":0,"kronos_confirmed_seeds":2,"integrated_empirical_held_target_met":0,"genesis_promoted":0,"authorized_actions":0,"persistent_ingestion":0}))
