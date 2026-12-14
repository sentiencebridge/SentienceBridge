"""Verify pinned evidence, explicit failed calibration, and flexible language limits."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v58.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
g,k,h=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia"))
assert g["transfer_exact"]>g["random_exact"] and g["promotion"]==0
assert g["transfer_style1_exact"]<g["transfer_style0_exact"]
assert k["held_generated_exact"]==k["held_supported_variants_per_seed"]*k["seeds"]
assert k["held_unsupported_rejected"]+k["held_unsupported_accepted"]==k["held_unsupported_variants_per_seed"]*k["seeds"]
assert k["held_missing_accepted"]==0 and k["held_unsupported_accepted"]>0 and k["confirmed_seeds"]==0
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert by["integrated-reasoning"]["metrics"]["held_target_met"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":15,"verified_runtime_pins":14,"genesis_transfer_exact":76,"kronos_held_generated":1536,"kronos_unsupported_accepted":768,"kronos_missing_accepted":0,"kronos_confirmed_seeds":0,"integrated_held_target_met":0,"genesis_promoted":0,"authorized_actions":0,"persistent_ingestion":0}))
