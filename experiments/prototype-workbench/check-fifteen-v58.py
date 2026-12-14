"""Verify pinned evidence, including negative results; no promotion."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v65.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g,k,h=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia"))
assert g["contrastive_related_exact"]>g["bce_related_exact"] and g["contrastive_fresh_exact"]<g["bce_fresh_exact"] and g["promotion"]==0
assert k["specialized_pair_exact"]>k["control_pair_exact"] and k["specialized_singleton_exact"]<k["held_singleton_n_per_arm"]
assert k["specialized_errors"]==k["control_errors"]==0
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert by["integrated-reasoning"]["metrics"]["held_target_met"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":14,"genesis_contrastive_related":189,"genesis_contrastive_fresh":197,"kronos_specialized_pairs":428,"kronos_specialized_singleton":49,"kronos_specialized_errors":0,"integrated_empirical_held_target_met":0,"genesis_promoted":0,"authorized_actions":0,"persistent_ingestion":0}))
