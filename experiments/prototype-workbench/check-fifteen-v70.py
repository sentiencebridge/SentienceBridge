"""Validate recorded outcomes and pinned source, not independent reruns of all training."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v77.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia","phi":"phi"}
assert len(by)==16
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
 assert by[name]["conclusion"]=="success",name
assert by["atlas"]["version"]=="V61" and by["integrated-reasoning"]["version"]=="V55"
g,k,o,p,a,game,inv=(by[n]["metrics"] for n in ("genesis-eden","kronos","omega","phi","athena","ashgrove","enterprise-inventory"))
assert g["reversed_candidate"]==104 and g["new_location_candidate"]==80 and g["promotion"]==0
assert k["candidate_exact"]==688 and k["control_exact"]==762 and k["candidate_length"]==900
assert o["phi_brier"]>o["control_brier"] and o["phi_regressed_groups"]==16
assert p["recurrence_n"]==p["recurrence_exact"]==3072 and p["fibonacci_mean_error"]>p["golden_mean_error"]
assert a["live_server_test"]==a["staging_deployed"]==0
assert a["server_source_review"]==1 and a["negative_identity_cases"]==2
assert game["npc_save_browser_pass"]==1 and inv["browser_reconcile_pass"]==1 and inv["production_writes"]==0
assert p["authority"]==p["promotion"]==p["ingestion"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":len(by),"verified_runtime_pins":len(mapping),"omega_control_brier":o["control_brier"],"omega_phi_brier":o["phi_brier"],"phi_recurrence_exact":p["recurrence_exact"],"genesis_reversed_exact":g["reversed_candidate"],"kronos_aligned_control_exact":k["control_exact"],"athena_server_source_review":a["server_source_review"],"ashgrove_npc_save":game["npc_save_browser_pass"],"inventory_reconcile":inv["browser_reconcile_pass"],"genesis_promoted":g["promotion"]}))
