"""Integration contracts only. No imported live Cognitive Lab/Genesis/Ethos."""
import json
from world_v1 import ACTIONS,AGENTS,LIMIT,inside
def cognitive_packet(obs,memory):
    # Only per-agent observed or communicated data; no world object, tools or credentials.
    rows=[dict(t,xy=list(q)) for q,t in sorted(memory.items())]
    if len(rows)>49:raise ValueError("memory bound")
    packet={"schema":"eden.cognition.v2","observation":obs,"remembered_tiles":rows,"allowed_actions":list(ACTIONS)}
    # Detach host objects, cap serialized packet.
    raw=json.dumps(packet,allow_nan=False)
    if len(raw.encode())>16000:raise ValueError("packet bound")
    return json.loads(raw)
def genesis_packet(obs):
    return cognitive_packet(obs,{})
def proposal(obs,action,share=None):
    return {"schema":"eden.proposal.v2","agent":obs["agent"],"tick":obs["tick"],"action":action,"share":share}
def ethos_gate(obs,p,paused=False):
    # Local fixture validates all authority-relevant fields; actual Ethos integration is future work.
    if paused or type(p) is not dict or set(p)!={"schema","agent","tick","action","share"}:return False
    if p["schema"]!="eden.proposal.v2" or p["agent"]!=obs["agent"] or p["agent"] not in AGENTS or type(p["tick"]) is not int or p["tick"]!=obs["tick"] or not 0<=p["tick"]<LIMIT or type(p["action"]) is not str or p["action"] not in ACTIONS:return False
    s=p["share"]
    return s is None or (type(s) is list and len(s)==2 and all(type(x) is int for x in s) and any(t["xy"]==s and t["kind"] in ("source","floor") for t in obs["tiles"]))
