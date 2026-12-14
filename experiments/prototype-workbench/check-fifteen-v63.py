"""Verify pinned sources, positive and negative results; no promotion."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v70.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
 assert by[name]["conclusion"]=="success",name
g,k,h,i,a,game,p,o=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia","integrated-reasoning","athena","ashgrove","prometheus","omega"))
assert g["updates_per_arm"]==180 and g["curriculum_surface_exact"]==126 and g["control_surface_exact"]==2 and g["promotion"]==0
assert g["curriculum_held_memory"]>g["control_held_memory"] and g["hybrid_memory"]==109
assert k["pairwise_exact"]==159 and k["pairwise_exact"]>k["control_exact"] and k["seed3_pairwise_exact"]<k["seed3_control_exact"]
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert i["confirmed"]==i["stream_certificate"]==i["one_answer_certificate"]==i["agreement_certificate"]==0
assert a["live_server_test"]==a["external_requests"]==0 and a["browser_playtest_pass"]==game["browser_playtest_pass"]==1
assert p["stable_errors"]==0 and p["stable_accepted"]==120 and o["sparse_guarded_brier"]>o["best_brier"]
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":len(by),"verified_runtime_pins":len(mapping),"genesis_surface_exact":g["curriculum_surface_exact"],"genesis_surface_n":g["held_surface_n"],"genesis_hybrid_memory":g["hybrid_memory"],"kronos_pairwise_exact":k["pairwise_exact"],"kronos_sequence_n":k["sequence_n"],"integrated_agreement_certificate":i["agreement_certificate"],"athena_browser_playtest":a["browser_playtest_pass"],"athena_live_server_test":a["live_server_test"],"ashgrove_browser_playtest":game["browser_playtest_pass"],"genesis_promoted":g["promotion"],"authorized_actions":k["authorized_actions"],"persistent_ingestion":k["ingestion"]}))
