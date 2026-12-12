"""Bounded selective communication. No hidden state or learned language."""
from world_v2 import choose_share,adaptive_plan
def selective_share(obs,memory,sent,cooldown=12):
    # Only transmit resource changes outside the visible peer's sensor range.
    peer=obs["peers"][0]["position"] if obs["peers"] else None
    options=[]
    for t in obs["tiles"]:
        q=tuple(t["xy"]);old=memory.get(q)
        if t["kind"] not in ("source","floor"):continue
        changed=old is not None and old["kind"]!=t["kind"] and "source" in (old["kind"],t["kind"])
        if not changed and t["kind"]!="source":continue
        if peer is not None and sum(abs(a-b) for a,b in zip(q,peer))<=2:continue
        prev=sent.get(q)
        signature=(t["kind"],t["stock"])
        if prev and prev[0]==signature and obs["tick"]-prev[1]<cooldown:continue
        options.append((0 if changed else 1, q,signature))
    if not options:return None
    _,q,signature=min(options);sent[q]=(signature,obs["tick"]);return list(q)
