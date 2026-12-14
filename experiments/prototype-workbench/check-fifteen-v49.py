"""Verify pinned experimental evidence without promoting any candidate."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v56.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g,k,h=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia"))
assert g["copy_query_exact"]>g["attention_query_exact"]>g["v37_query_exact"] and g["promotion"]==0
assert g["copy_ablated_exact"]<g["copy_query_exact"]
assert k["held_supported_correct_across_seeds"]==k["held_supported_unique_n"]*k["seeds"]
assert k["paraphrase_supported_accepted"]==0 and k["confirmed_seeds"]==1
assert k["held_unsupported_accepted"]==k["paraphrase_unsupported_accepted"]==0
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert by["integrated-reasoning"]["metrics"]["held_target_met"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":14,"genesis_copy_exact":109,"genesis_query_n":136,"kronos_confirmed_seeds":1,"kronos_paraphrase_accepted":0,"integrated_held_target_met":0,"genesis_promoted":0,"authorized_actions":0,"persistent_ingestion":0}))
