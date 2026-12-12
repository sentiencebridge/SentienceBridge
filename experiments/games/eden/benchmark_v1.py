"""Fixed-budget memory ablation and tabular Q-learning baseline.
Training/evaluation seeds disjoint. No model or production changes.
"""
import json,random
from collections import defaultdict
from world_v1 import World,AGENTS,ACTIONS,DIR,advance,distance,remember,plan,LIMIT
def state(obs):
    p=tuple(obs["position"]);tiles={tuple(t["xy"]):t for t in obs["tiles"]}
    peers={tuple(t["position"]) for t in obs["peers"]}
    open_mask=tuple(int(advance(p,d) in tiles and tiles[advance(p,d)]["kind"]!="wall" and advance(p,d) not in peers) for d in DIR)
    targets=[q for q,t in tiles.items() if (t["kind"]=="depot" if obs["cargo"] else t["kind"]=="source" and t["stock"])]
    target=min(targets,key=lambda q:(distance(p,q),q)) if targets else None
    sign=lambda x:(x>0)-(x<0)
    toward=(sign(target[0]-p[0]),sign(target[1]-p[1])) if target else (2,2)
    return (obs["cargo"],open_mask,toward,tiles[p]["kind"],tiles[p]["stock"])
def greedy(table,key,rng):
    values=table.get(key,[0.]*len(ACTIONS));best=max(values)
    return rng.choice([i for i,v in enumerate(values) if v==best])
def episode(seed,mode,rng,table=None,train=False,epsilon=.15):
    world=World(seed);maps={a:{} for a in AGENTS};blocked=0;reward=0.;visits={a:set() for a in AGENTS}
    while not (world.terminated or world.truncated):
        a=world.active;obs=world.observe(a);visits[a].add(tuple(obs["position"]))
        if mode=="random":action=rng.choice(ACTIONS)
        elif mode in ("reactive","memory"):action=plan(obs,maps[a] if mode=="memory" else {},rng)
        elif mode=="q":
            key=state(obs);i=rng.randrange(len(ACTIONS)) if train and rng.random()<epsilon else greedy(table,key,rng);action=ACTIONS[i]
        else:raise ValueError(mode)
        out=world.step(a,action);remember(maps[a],obs);blocked+=out["event"]=="blocked";reward+=out["reward"]
        if mode=="q" and train:
            # One-action transition; peer action not yet applied. Shared policy, partial state.
            next_key=state(world.observe(a));future=0. if out["terminated"] or out["truncated"] else max(table.get(next_key,[0.]*len(ACTIONS)))
            values=table.setdefault(key,[0.]*len(ACTIONS));values[i]+=.2*(out["reward"]+.95*future-values[i])
    return {"delivered":world.delivered,"by_agent":world.by_agent,"success":int(world.terminated),"blocked":blocked,"ticks":world.tick,"reward":round(reward,3),"visited":sum(map(len,visits.values()))}
def main():
    test_seeds=list(range(10000,10032))
    table={};rng=random.Random(204)
    for i in range(160):episode(i,"q",rng,table,True,epsilon=max(.08,.5-i/400))
    for mode in ("random","reactive","memory","q_untrained","q_trained"):
        records=[episode(s,"q" if mode.startswith("q_") else mode,random.Random(80000+s),table if mode=="q_trained" else {}) for s in test_seeds]
        result={"protocol":"eden-v1","policy":mode,"episodes":len(records),"successes":sum(r["success"] for r in records),"deliveries":sum(r["delivered"] for r in records),"agent_deliveries":{a:sum(r["by_agent"][a] for r in records) for a in AGENTS},"blocked":sum(r["blocked"] for r in records),"ticks":sum(r["ticks"] for r in records),"mean_visited":sum(r["visited"] for r in records)/len(records)}
        assert result["deliveries"]<=8*len(records) and result["ticks"]<=LIMIT*len(records)
        print(json.dumps(result),flush=True)
    print(json.dumps({"protocol":"eden-v1-summary","training_episodes":160,"learned_states":len(table),"held_seeds":test_seeds,"authority":False,"caveat":"Two agents share objective; no social communication, emergent behavior claim, external actions, or saved neural weights. Q baseline approximates partial observations with immediate post-action transition."}),flush=True)
if __name__=="__main__":main()
