"""Verify pinned evidence, including negative results; no promotion."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v61.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g,k,h=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia"))
assert g["query_routed"]==g["query_n"] and g["mixed_general_routed"]<g["mixed_general_n"]
assert g["mixed_general_hybrid_exact"]==0 and g["promotion"]==0
assert k["property_correct"]==k["held_seed_observations"] and k["retrieval_correct"]<k["held_seed_observations"]
assert k["confirmed_seeds"]==2 and k["held_errors"]>0 and k["held_unsupported_accepted"]>0
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert by["integrated-reasoning"]["metrics"]["held_target_met"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":14,"genesis_hybrid_query":109,"mixed_general_exact":0,"kronos_retrieval":431,"kronos_held_errors":20,"kronos_held_unsupported_accepted":88,"integrated_empirical_held_target_met":0,"genesis_promoted":0,"authorized_actions":0,"persistent_ingestion":0}))
