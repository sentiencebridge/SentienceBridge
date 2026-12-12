"""Matched held-world comparisons; checkpoint reload between learning stages."""
import json,random,tempfile,copy
from pathlib import Path
from world_v2 import WorldV2,AGENTS,ACTIONS,LIMIT,TARGET,plan,incorporate,choose_share,adaptive_plan
from benchmark_v1 import state,greedy
from learning_v2 import save,load
def episode(seed,mode,rng,table=None,train=False,dynamic=True,epsilon=.15):
    w=WorldV2(seed,dynamic);maps={a:{} for a in AGENTS};blocked=0;before=0;after=0
    while not (w.terminated or w.truncated):
        a=w.active;o=w.observe(a);share=None
        if mode=="random":act=rng.choice(ACTIONS)
        elif mode=="reactive":act=plan(o,{},rng)
        elif mode=="memory":act=plan(o,maps[a],rng)
        elif mode in ("adaptive","communicating"):
            if mode=="communicating":share=choose_share(o,maps[a])
            incorporate(maps[a],o,mode=="communicating");act=adaptive_plan(o,maps[a],rng)
        elif mode=="q":
            k=state(o);i=rng.randrange(len(ACTIONS)) if train and rng.random()<epsilon else greedy(table,k,rng);act=ACTIONS[i]
        else:raise ValueError(mode)
        out=w.step(a,act,share);incorporate(maps[a],o,mode=="communicating")
        blocked+=out["event"]=="blocked"
        if out["event"]=="deliver":
            if out["tick"]<=36:before+=1
            else:after+=1
        if mode=="q" and train:
            nk=state(w.observe(a));future=0. if w.terminated or w.truncated else max(table.get(nk,[0.]*len(ACTIONS)))
            values=table.setdefault(k,[0.]*len(ACTIONS));values[i]+=.2*(out["reward"]+.95*future-values[i])
    return dict(success=int(w.terminated),deliveries=w.delivered,blocked=blocked,ticks=w.tick,messages=w.sent,relocations=w.relocations,before=before,after=after,by_agent=w.by_agent)
def train(table,start,n,dynamic):
    for i in range(start,start+n):episode(i,"q",random.Random(5000+i),table,True,dynamic,max(.08,.5-i/600))
def main():
    initial={};train(initial,0,160,False)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"policy.json";save(p,initial,160);restored,n=load(p);assert restored==initial and n==160
        static=copy.deepcopy(restored);adaptive=copy.deepcopy(restored)
        train(static,n,160,False);train(adaptive,n,160,True)
        save(p,adaptive,320);adaptive,n=load(p);assert n==320
        # Compare equal training budgets, no evaluation-time updates.
        for dynamic in (False,True):
            for name,mode,t in [("random","random",None),("reactive","reactive",None),("memory","memory",None),("adaptive_memory","adaptive",None),("communication","communicating",None),("q_untrained","q",{}),("q_static_320","q",static),("q_adapted_320","q",adaptive)]:
                rs=[episode(s,mode,random.Random(80000+s),t,False,dynamic) for s in range(11000,11064)]
                result={k:sum(r[k] for r in rs) for k in ("success","deliveries","blocked","ticks","messages","relocations","before","after")}
                result.update(protocol="eden-v2",condition="changing" if dynamic else "stationary",policy=name,episodes=len(rs),by_agent={a:sum(r["by_agent"][a] for r in rs) for a in AGENTS})
                assert result["ticks"]<=LIMIT*len(rs) and result["deliveries"]<=TARGET*len(rs)
                print(json.dumps(result),flush=True)
        print(json.dumps(dict(protocol="eden-v2-checkpoint",restored=True,training_episodes=n,initial_states=len(initial),static_states=len(static),adapted_states=len(adaptive),authority=False,caveat="Handwritten truthful messages, not learned language. Q update approximates partial observation with immediate post-action bootstrap. No evaluation updates or uploaded checkpoints.")),flush=True)
if __name__=="__main__":main()
