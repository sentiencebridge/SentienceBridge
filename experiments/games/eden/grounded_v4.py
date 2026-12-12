"""Observation-derived action mask and bounded adapter execution. No live external systems."""
from world_v1 import ACTIONS,DIR,advance
from adapters_v2 import cognitive_packet,genesis_packet,proposal,ethos_gate
def allowed(obs):
    p=tuple(obs["position"]);tiles={tuple(t["xy"]):t for t in obs["tiles"]};peers={tuple(t["position"]) for t in obs["peers"]}
    actions=[]
    for d in DIR:
        q=advance(p,d)
        if q in tiles and tiles[q]["kind"]!="wall" and q not in peers:actions.append(d)
    t=tiles[p]
    if t["kind"]=="source" and t["stock"] and not obs["cargo"]:actions.append("collect")
    if t["kind"]=="depot" and obs["cargo"]:actions.append("deliver")
    return tuple(actions+["wait"])
def packet(obs,memory):
    p=cognitive_packet(obs,memory);p["allowed_actions"]=list(allowed(obs));return p
def execute(session,p):
    obs=session.world.observe(session.world.active)
    if not ethos_gate(obs,p,session.paused) or p["action"] not in allowed(obs):raise ValueError("denied proposal")
    return session.step(p["action"],p["share"])
