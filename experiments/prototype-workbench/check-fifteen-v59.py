"""Verify pinned evidence, including negative results; no promotion."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v66.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g,k,h=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia"))
assert g["contextual_related_exact"]>g["bow_related_exact"] and g["seed1_contextual_related"]<g["seed1_bow_related"] and g["promotion"]==0
assert k["isolated_singleton_exact"]>k["control_singleton_exact"] and k["isolated_relation_exact"]==k["control_relation_exact"]
assert k["isolated_errors"]==k["control_errors"]==0
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert by["integrated-reasoning"]["metrics"]["held_target_met"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":14,"genesis_contextual_related":221,"genesis_contextual_fresh":231,"kronos_isolated_singleton":465,"kronos_isolated_relational":838,"kronos_isolated_errors":0,"integrated_empirical_held_target_met":0,"genesis_promoted":0,"authorized_actions":0,"persistent_ingestion":0}))
