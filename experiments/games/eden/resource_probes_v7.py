"""One randomly sampled stale-resource belief per independent simulated world.
Only the evaluator uses ground truth; policies see observed memory age.
"""
import json,random
from world_v2 import WorldV2,AGENTS,incorporate,adaptive_plan
def probe(seed,dynamic):
    w=WorldV2(seed,dynamic);rng=random.Random(seed+90000);maps={a:{} for a in AGENTS};candidates=[]
    while not(w.terminated or w.truncated):
        a=w.active;o=w.observe(a);visible={tuple(t["xy"]) for t in o["tiles"]}
        # Candidate choice uses remembered source sightings only, not world truth.
        for q,t in maps[a].items():
            if q not in visible and t["kind"]=="source":
                candidates.append(dict(age=o["tick"]-t["tick"],correct=q in w.sources))
        incorporate(maps[a],o,False);w.step(a,adaptive_plan(o,maps[a],rng))
    if not candidates:return None
    return dict(world=seed,**random.Random(seed+180000).choice(candidates))
def main():
    data={}
    for dynamic in (False,True):
        condition="changing" if dynamic else "stationary";data[condition]={}
        for split,start in (("calibration",17000),("evaluation",18000)):
            rows=[probe(s,dynamic) for s in range(start,start+256)]
            data[condition][split]=[r for r in rows if r is not None]
    print(json.dumps(data,separators=(",",":")))
if __name__=="__main__":main()
