"""Read-only, bounded replay of actual simulated actions; no server or tool access."""
import json,random
from world_v2 import WorldV2,incorporate,adaptive_plan,AGENTS,LIMIT
from policy_v3 import selective_share
def replay(seed=17):
    w=WorldV2(seed);rng=random.Random(17);maps={a:{} for a in AGENTS};sent={a:{} for a in AGENTS};frames=[{"world":w.snapshot(),"observation":None,"outcome":None}]
    while not(w.terminated or w.truncated):
        a=w.active;o=w.observe(a);s=selective_share(o,maps[a],sent[a]);incorporate(maps[a],o,True);out=w.step(a,adaptive_plan(o,maps[a],rng),s)
        frames.append({"world":w.snapshot(),"observation":o,"outcome":out})
    assert len(frames)<=LIMIT+1
    return frames
if __name__=="__main__":print(json.dumps({"schema":"eden.replay.v3","frames":replay()},separators=(",",":")))
