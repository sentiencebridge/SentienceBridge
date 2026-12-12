"""Matched held worlds: selective communication and correct own-turn Q bootstrap."""
import json,random
from world_v2 import WorldV2,AGENTS,ACTIONS,LIMIT,incorporate,adaptive_plan,choose_share
from benchmark_v1 import state,greedy
from policy_v3 import selective_share
def episode(seed,mode,table=None,train=False,dynamic=True):
    rng=random.Random(120000+seed);w=WorldV2(seed,dynamic);maps={a:{} for a in AGENTS};sent={a:{} for a in AGENTS};pending={};blocked=0
    def update(a,obs,terminal=False):
        if a not in pending:return
        k,i,reward=pending.pop(a);v=table.setdefault(k,[0.]*len(ACTIONS))
        future=0. if terminal else max(table.get(state(obs),[0.]*len(ACTIONS)))
        v[i]+=.2*(reward+.95*future-v[i])
    while not(w.terminated or w.truncated):
        a=w.active;o=w.observe(a);share=None
        if mode.startswith("q"):
            if train and mode=="q_own_turn":update(a,o)
            k=state(o);i=rng.randrange(len(ACTIONS)) if train and rng.random()<.2 else greedy(table,k,rng);action=ACTIONS[i]
        else:
            if mode=="broadcast":share=choose_share(o,maps[a])
            if mode=="selective":share=selective_share(o,maps[a],sent[a])
            incorporate(maps[a],o,mode!="memory");action=adaptive_plan(o,maps[a],rng)
        out=w.step(a,action,share);blocked+=out["event"]=="blocked"
        if train and mode.startswith("q"):
            pending[a]=(k,i,out["reward"])
            if mode=="q_immediate":update(a,w.observe(a),w.terminated or w.truncated)
    if train and mode=="q_own_turn":
        for a in AGENTS:update(a,w.observe(a),True)
    return dict(success=int(w.terminated),deliveries=w.delivered,ticks=w.tick,messages=w.sent,blocked=blocked)
def main():
    tables={}
    for mode in ("q_immediate","q_own_turn"):
        table={};tables[mode]=table
        for seed in range(320):episode(seed,mode,table,True,seed>=160)
    for dynamic in (False,True):
        for mode in ("memory","broadcast","selective","q_immediate","q_own_turn"):
            rs=[episode(s,mode,tables.get(mode),False,dynamic) for s in range(13000,13064)]
            print(json.dumps(dict(protocol="eden-v3",mode=mode,dynamic=dynamic,episodes=len(rs),**{k:sum(r[k] for r in rs) for k in rs[0]},authority=False)),flush=True)
if __name__=="__main__":main()
