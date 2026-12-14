"""Verify pinned runtime sources and recorded successes and limitations."""
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);by={r["track"]:r for r in json.loads((root/"cycle-v72.json").read_text())}
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"integrated","genesis-eden":"language","neural-core":"memory","kronos":"kronos","hestia":"hestia"}
assert len(by)==15
for name,path in mapping.items():
 assert subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()==by[name]["commit"],name
 assert by[name]["conclusion"]=="success",name
g,k,h,i,a,game,p,o=(by[n]["metrics"] for n in ("genesis-eden","kronos","hestia","integrated-reasoning","athena","ashgrove","prometheus","omega"))
assert g["candidate_paraphrase"]==g["control_paraphrase"]==254 and g["promotion"]==0
assert g["candidate_held_memory"]<g["control_held_memory"] and g["hybrid_memory"]==109
assert k["attention_exact"]==255 and k["control_exact"]==92 and k["length4_exact"]==k["length5_exact"]==0
assert k["authorized_actions"]==k["ingestion"]==h["ingestion_authorized"]==0
assert i["confirmed"]==i["stream_certificate"]==i["fixed_policy_certificate"]==0
assert a["live_server_test"]==a["external_requests"]==0 and a["browser_playtest_pass"]==game["browser_playtest_pass"]==1
assert game["learned_topic_exact"]==9 and game["learned_npc_reflection"]==0
assert p["corroborated_correct"]==p["corroborated_accepted"]==114 and o["candidate_brier"]>o["best_brier"]
assert json.loads((root/"genesis-champion.json").read_text())["champion"]["version"]=="V23"
print(json.dumps({"tracks":len(by),"verified_runtime_pins":len(mapping),"genesis_paraphrase_exact":g["candidate_paraphrase"],"genesis_hybrid_memory":g["hybrid_memory"],"kronos_attention_exact":k["attention_exact"],"kronos_long_sequence_exact":k["length4_exact"]+k["length5_exact"],"integrated_fixed_certificate":i["fixed_policy_certificate"],"athena_live_server_test":a["live_server_test"],"ashgrove_learned_topic_exact":game["learned_topic_exact"],"genesis_promoted":g["promotion"],"authorized_actions":k["authorized_actions"],"persistent_ingestion":k["ingestion"]}))
