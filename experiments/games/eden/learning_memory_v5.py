"""Q policy with explicit recalled target features, no oracle map or model authority."""
import random,json
from world_v2 import WorldV2,AGENTS,ACTIONS,adaptive_plan,incorporate
from world_v1 import distance
from grounded_v4 import allowed
from benchmark_v1 import state
def features(o,memory,mode):
    k=state(o)
    if mode=="local":return k
    p=tuple(o["position"]);now=o["tick"]
    targets=[q for q,t in memory.items() if (t["kind"]=="depot" if o["cargo"] else t["kind"]=="source" and now-t["tick"]<=24)]
    target=min(targets,key=lambda q:(distance(p,q),q)) if targets else None
    sign=lambda v:(v>0)-(v<0)
    return k+((sign(target[0]-p[0]),sign(target[1]-p[1])) if target is not None else (2,2),)
def episode(seed,mode,table,rng,train=False,dynamic=True):
    w=WorldV2(seed,dynamic);maps={a:{} for a in AGENTS};pending={}
    def update(a,o,terminal=False):
        if a not in pending:return
        k,i,r=pending.pop(a);v=table.setdefault(k,[0.]*len(ACTIONS));nv=table.get(features(o,maps[a],mode),[0.]*len(ACTIONS))
        future=0. if terminal else max(nv[ACTIONS.index(j)] for j in allowed(o))
        v[i]+=.2*(r+.95*future-v[i])
    while not(w.terminated or w.truncated):
        a=w.active;o=w.observe(a);incorporate(maps[a],o,False)
        if mode=="planner":act=adaptive_plan(o,maps[a],rng)
        else:
            if train:update(a,o)
            k=features(o,maps[a],mode);js=[ACTIONS.index(j) for j in allowed(o)];v=table.get(k,[0.]*len(ACTIONS));best=max(v[j] for j in js)
            i=rng.choice(js) if train and rng.random()<.2 else rng.choice([j for j in js if v[j]==best]);act=ACTIONS[i]
        out=w.step(a,act)
        if train and mode!="planner":pending[a]=(k,i,out["reward"])
    if train:
        for a in AGENTS:update(a,w.observe(a),True)
    return dict(success=int(w.terminated),deliveries=w.delivered,ticks=w.tick)
def main():
    for replica in (51,52):
        tables={}
        for mode in ("local","recall"):
            t={};tables[mode]=t
            for s in range(320):episode(s,mode,t,random.Random(replica*100000+s),True,s>=160)
        for dynamic in (False,True):
            for mode in ("planner","local","recall"):
                rs=[episode(s,mode,tables.get(mode,{}),random.Random(replica*100000+s),False,dynamic) for s in range(15000,15064)]
                print(json.dumps(dict(protocol="eden-v5",replica=replica,mode=mode,dynamic=dynamic,episodes=len(rs),states=len(tables.get(mode,{})),**{k:sum(r[k] for r in rs) for k in rs[0]},authority=False,caveat="Recall uses prior observed tiles and explicit relative-direction features; no existing Genesis or Cognitive Lab model invoked.")),flush=True)
if __name__=="__main__":main()
