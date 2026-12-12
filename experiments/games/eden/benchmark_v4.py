"""Matched own-turn Q learning with observable action masks, two seeds."""
import random,json
from world_v2 import WorldV2,AGENTS,ACTIONS,adaptive_plan,incorporate
from benchmark_v1 import state
from grounded_v4 import allowed
def episode(seed,mode,table,rng,train=False,dynamic=True):
    w=WorldV2(seed,dynamic);maps={a:{} for a in AGENTS};pending={};blocked=unavailable=0
    def indices(o):
        return [ACTIONS.index(a) for a in allowed(o)] if mode=="masked" else list(range(len(ACTIONS)))
    def update(a,o,terminal=False):
        if a not in pending:return
        k,i,r=pending.pop(a);v=table.setdefault(k,[0.]*len(ACTIONS));nv=table.get(state(o),[0.]*len(ACTIONS))
        future=0. if terminal else max(nv[j] for j in indices(o))
        v[i]+=.2*(r+.95*future-v[i])
    while not(w.terminated or w.truncated):
        a=w.active;o=w.observe(a)
        if mode=="memory":
            incorporate(maps[a],o,False);act=adaptive_plan(o,maps[a],rng)
        else:
            if train:update(a,o)
            k=state(o);js=indices(o);v=table.get(k,[0.]*len(ACTIONS));best=max(v[j] for j in js)
            i=rng.choice(js) if train and rng.random()<.2 else rng.choice([j for j in js if v[j]==best]);act=ACTIONS[i]
        out=w.step(a,act);blocked+=out["event"]=="blocked";unavailable+=out["event"]=="unavailable"
        if train and mode!="memory":pending[a]=(k,i,out["reward"])
    if train:
        for a in AGENTS:update(a,w.observe(a),True)
    return dict(success=int(w.terminated),deliveries=w.delivered,ticks=w.tick,blocked=blocked,unavailable=unavailable)
def main():
    for replica in (41,42):
        tables={}
        for mode in ("unmasked","masked"):
            t={};tables[mode]=t
            for s in range(320):episode(s,mode,t,random.Random(replica*100000+s),True,s>=160)
        for dynamic in (False,True):
            for mode in ("memory","unmasked","masked"):
                rs=[episode(s,mode,tables.get(mode,{}),random.Random(replica*100000+s),False,dynamic) for s in range(14000,14064)]
                print(json.dumps(dict(protocol="eden-v4",replica=replica,mode=mode,dynamic=dynamic,episodes=len(rs),**{k:sum(r[k] for r in rs) for k in rs[0]},authority=False,caveat="Mask uses direct observation only; same training episodes, own-turn Q update, no live model integration or uploaded weights.")),flush=True)
if __name__=="__main__":main()
