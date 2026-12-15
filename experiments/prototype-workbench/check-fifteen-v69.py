"""Verify reviewed source pins and distinct benchmark scopes; no model promotion."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v76.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia","phi":"phi"}
assert len(by)==16
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
 assert by[name]["conclusion"]=="success",name
assert by["atlas"]["version"]=="V61" and by["integrated-reasoning"]["version"]=="V55"
g,k,a,game,inv,p=(by[n]["metrics"] for n in ("genesis-eden","kronos","athena","ashgrove","enterprise-inventory","phi"))
assert g["fresh_query_first_candidate"]==111 and g["promotion"]==0
assert k["candidate_length"]==900 and k["candidate_exact"]==790 and k["control_exact"]==512
assert k["authorized_actions"]==k["ingestion"]==0
assert a["live_server_test"]==a["staging_deployed"]==0
assert game["npc_save_browser_pass"]==1 and inv["browser_review_pass"]==1 and inv["production_writes"]==0
assert p["phi_excess"]<p["sobol_excess"] and p["hybrid_exact"]<p["recent_exact"]
assert p["authority"]==p["promotion"]==p["ingestion"]==0
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":len(by),"verified_runtime_pins":len(mapping),"phi_excess_expected_brier":p["phi_excess"],"omega_brier":by["omega"]["metrics"]["best_brier"],"kronos_length_exact":k["candidate_length"],"kronos_sequence_exact":k["candidate_exact"],"ashgrove_npc_save":game["npc_save_browser_pass"],"inventory_browser":inv["browser_review_pass"],"athena_staging_deployed":a["staging_deployed"],"genesis_promoted":g["promotion"]}))
