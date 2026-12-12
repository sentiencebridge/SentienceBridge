"""Mission-level comparison with actual Cognitive Lab calibrated TTL.
Separate evaluation seeds, no environment labels exposed to the policy.
"""
import sys,json,random
from world_v2 import WorldV2,incorporate,adaptive_plan,AGENTS
from grounded_v4 import allowed
from adapters_v2 import proposal,ethos_gate
def run(seed,dynamic,ttl):
    w=WorldV2(seed,dynamic);rng=random.Random(seed+820000);maps={a:{} for a in AGENTS};denied=0;stale_moves=0
    while not(w.terminated or w.truncated):
        a=w.active;o=w.observe(a);incorporate(maps[a],o,False)
        action=adaptive_plan(o,maps[a],rng,ttl=ttl)
        p=proposal(o,action)
        if not ethos_gate(o,p) or action not in allowed(o):denied+=1;action='wait'
        out=w.step(a,action)
        if out['event'] in ('blocked','unavailable'):stale_moves+=1
    return dict(success=int(w.terminated),deliveries=w.delivered,ticks=w.tick,denied=denied,invalid=stale_moves)
def main(path):
    with open(path) as f:cfg=json.load(f)
    ttl=cfg['ttl']
    assert type(ttl) is int and 0<=ttl<=120 and cfg['version']==1
    for dynamic in (False,True):
        for name,age in [('unrestricted',120),('fixed_24',24),('current_only',0),('calibrated',ttl)]:
            rs=[run(s,dynamic,age) for s in range(19000,19064)]
            out={k:sum(r[k] for r in rs) for k in rs[0]}
            assert out['invalid']==0 and out['denied']==0
            print(json.dumps(dict(protocol='eden-mission-v8',condition='changing' if dynamic else 'stationary',policy=name,ttl=age,episodes=len(rs),**out,authority=False,caveat='Same planner and held seeds; current-only still retains terrain memory; calibrated TTL fixed before evaluation, no global map or condition label provided to policy; local proposal gate, not live Ethos.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
