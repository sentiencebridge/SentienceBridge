"""Verify pinned evidence and retained limitations; no model promotion."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v67.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
 assert by[name]["conclusion"]=="success",name
g,k,h,i=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia","integrated-reasoning"))
assert g["seed1_ranked_related"]>g["seed1_contextual_related"] and g["seed2_ranked_related"]>g["seed2_contextual_related"]
assert g["reserved_prompt_n"]==8 and g["promotion"]==0
assert k["gradient_updates_per_arm"]==1300 and k["isolated_singleton_exact"]>k["control_singleton_exact"] and k["isolated_relation_exact"]>=k["control_relation_exact"]
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert i["held_target_met"]==1 and i["stream_certificate"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":len(by),"verified_runtime_pins":len(mapping),"genesis_ranked_related":g["ranked_related_exact"],"genesis_reserved_n":g["reserved_prompt_n"],"kronos_learned_series_exact":k["series_exact"],"kronos_learned_series_n":k["series_n"],"integrated_empirical_held_target_met":i["held_target_met"],"integrated_stream_certificate":i["stream_certificate"],"genesis_promoted":g["promotion"],"authorized_actions":k["authorized_actions"],"persistent_ingestion":k["ingestion"]}))
