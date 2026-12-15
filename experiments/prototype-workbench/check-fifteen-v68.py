"""Verify pinned source and recorded benchmark tradeoffs."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v75.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
 assert by[name]["conclusion"]=="success",name
assert by["atlas"]["version"]=="V61" and by["integrated-reasoning"]["version"]=="V55" and by["omega"]["version"]=="V74"
o=by["omega"]["metrics"]
assert by["omega"]["source_run"]==49426543270 and o["n"]==4096
assert abs(o["best_brier"]-.2988134255203718)<1e-12 and o["candidate_brier"]>o["best_brier"]
assert by["workbench"]["metrics"]["tests_passed"]==1191
g,k,a,game=(by[n]["metrics"] for n in ("genesis-eden","kronos","athena","ashgrove"))
assert g["fresh_query_first_candidate"]==114 and g["fresh_two_entity_candidate"]<g["fresh_two_entity_control"] and g["promotion"]==0
assert k["candidate_length"]==900 and k["candidate_exact"]<k["control_exact"]
assert k["authorized_actions"]==k["ingestion"]==0
assert a["live_server_test"]==a["staging_deployed"]==0 and game["learned_episode_exact"]==6
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":len(by),"verified_runtime_pins":len(mapping),"reconciled_runtime_versions":1,"unchanged_runtime_versions":13,"omega_best_brier":o["best_brier"],"genesis_query_first":g["fresh_query_first_candidate"],"genesis_fact_first":g["fresh_two_entity_candidate"],"kronos_length_exact":k["candidate_length"],"kronos_sequence_exact":k["candidate_exact"],"athena_staging_deployed":a["staging_deployed"],"ashgrove_episode_exact":game["learned_episode_exact"],"genesis_promoted":g["promotion"]}))
