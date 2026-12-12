"""Observation-only change detection vs fixed TTL. No ground-truth policy input."""
import json,random
from world_v2 import WorldV2,incorporate,adaptive_plan,AGENTS
from grounded_v4 import allowed
from adapters_v2 import proposal,ethos_gate
def run(seed,dynamic,mode):
    w=WorldV2(seed,dynamic);rng=random.Random(seed+920000);maps={a:{} for a in AGENTS};last_change={a:-1000 for a in AGENTS};changes=0;denied=0
    while not(w.terminated or w.truncated):
        a=w.active;o=w.observe(a);m=maps[a]
        # Detect only a directly reobserved change in tile kind, not temporary stock depletion.
        if any(tuple(t['xy']) in m and m[tuple(t['xy'])]['kind']!=t['kind'] and {m[tuple(t['xy'])]['kind'],t['kind']}=={'floor','source'} for t in o['tiles']):
            last_change[a]=o['tick'];changes+=1
        incorporate(m,o,False)
        ttl=12 if mode=='fixed12' else 24 if mode=='fixed24' else (6 if o['tick']-last_change[a]<=24 else 24)
        action=adaptive_plan(o,m,rng,ttl=ttl)
        if not ethos_gate(o,proposal(o,action)) or action not in allowed(o):denied+=1;action='wait'
        out=w.step(a,action);assert out['event'] not in ('blocked','unavailable')
    return dict(success=int(w.terminated),deliveries=w.delivered,ticks=w.tick,denied=denied,changes=changes)
def main():
    for dynamic in (False,True):
        for mode in ('fixed12','fixed24','adaptive'):
            rs=[run(s,dynamic,mode) for s in range(20000,20064)]
            print(json.dumps(dict(protocol='eden-v9',dynamic=dynamic,mode=mode,episodes=len(rs),**{k:sum(r[k] for r in rs) for k in rs[0]},authority=False,caveat='Heuristic change detection from direct observations only, no policy learns ground truth; separate held seeds, same planner, no live model control.')),flush=True)
if __name__=='__main__':main()
