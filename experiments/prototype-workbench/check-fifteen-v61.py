"""Verify pinned runtime source and recorded positive and negative evidence; no promotion."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v68.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
 assert by[name]["conclusion"]=="success",name
g,k,h,i,a,game=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia","integrated-reasoning","athena","ashgrove"))
assert g["updates_per_arm"]==120 and g["curriculum_exact"]>g["control_exact"] and g["held_surface_exact"]==7 and g["promotion"]==0
assert k["language_roles_exact"]==k["language_property_exact"]==720 and k["language_exact"]==486
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert i["confirmed"]==0 and i["stream_certificate"]==0
assert a["live_server_test"]==0 and game["browser_playtest_pass"]==1
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":len(by),"verified_runtime_pins":len(mapping),"genesis_curriculum_exact":g["curriculum_exact"],"genesis_held_surface_exact":g["held_surface_exact"],"kronos_language_exact":k["language_exact"],"kronos_sequence_n":k["sequence_n"],"integrated_stream_certificate":i["stream_certificate"],"athena_live_server_test":a["live_server_test"],"ashgrove_browser_playtest":game["browser_playtest_pass"],"genesis_promoted":g["promotion"],"authorized_actions":k["authorized_actions"],"persistent_ingestion":k["ingestion"]}))
