"""Eden V1: deterministic bounded two-agent cooperative sandbox.
No network, real-world actions, pain, mortality or access to host tools.
"""
import random
from collections import deque
SIZE=7
AGENTS=("A","B")
DEPOT=(3,3)
WALLS=frozenset({(1,3),(2,3),(4,3),(5,3),(1,1),(5,5)})
START=((3,2),(3,4))
DIR={"north":(0,-1),"east":(1,0),"south":(0,1),"west":(-1,0)}
ACTIONS=(*DIR,"collect","deliver","wait")
LIMIT=120
TARGET=8
RADIUS=2
def valid_seed(seed):
    return type(seed) is int and 0<=seed<2**32
def inside(p):return 0<=p[0]<SIZE and 0<=p[1]<SIZE
def advance(p,d):dx,dy=DIR[d];return p[0]+dx,p[1]+dy
def distance(a,b):return abs(a[0]-b[0])+abs(a[1]-b[1])
class World:
    def __init__(self,seed):
        if not valid_seed(seed):raise ValueError("invalid seed")
        self.seed=seed;self.tick=0;self.delivered=0
        self.pos=dict(zip(AGENTS,START));self.cargo=dict.fromkeys(AGENTS,0)
        self.by_agent=dict.fromkeys(AGENTS,0)
        candidates=[(x,y) for y in range(SIZE) for x in range(SIZE) if (x,y) not in WALLS and (x,y) not in (*START,DEPOT) and distance((x,y),DEPOT)>=3]
        self.sources={p:0 for p in random.Random(seed).sample(candidates,5)}
    @property
    def active(self):return AGENTS[self.tick%len(AGENTS)]
    @property
    def terminated(self):return self.delivered>=TARGET
    @property
    def truncated(self):return self.tick>=LIMIT and not self.terminated
    def observe(self,agent):
        if agent not in AGENTS:raise ValueError("invalid agent")
        p=self.pos[agent];tiles=[]
        for y in range(SIZE):
            for x in range(SIZE):
                q=(x,y)
                if distance(p,q)>RADIUS:continue
                kind="wall" if q in WALLS else "depot" if q==DEPOT else "source" if q in self.sources else "floor"
                tiles.append({"xy":[x,y],"kind":kind,"stock":int(kind=="source" and self.sources[q]<=self.tick)})
        return {"version":1,"agent":agent,"tick":self.tick,"position":list(p),"cargo":self.cargo[agent],"tiles":tiles,"peers":[{"id":a,"position":list(self.pos[a])} for a in AGENTS if a!=agent and distance(p,self.pos[a])<=RADIUS]}
    def step(self,agent,action):
        if self.terminated or self.truncated:raise RuntimeError("episode ended")
        if agent!=self.active:raise ValueError("out of turn")
        if type(action) is not str or action not in ACTIONS:raise ValueError("action outside allowlist")
        p=self.pos[agent];reward=-.02;event="wait"
        if action in DIR:
            q=advance(p,action)
            if not inside(q) or q in WALLS or q in [self.pos[a] for a in AGENTS if a!=agent]:
                event="blocked";reward=-.1
            else:self.pos[agent]=q;event="move"
        elif action=="collect":
            if p in self.sources and self.sources[p]<=self.tick and self.cargo[agent]==0:
                self.cargo[agent]=1;self.sources[p]=self.tick+6;event="collect";reward=1.
            else:event="unavailable";reward=-.1
        elif action=="deliver":
            if p==DEPOT and self.cargo[agent]:
                self.cargo[agent]=0;self.delivered+=1;self.by_agent[agent]+=1;event="deliver";reward=5.
            else:event="unavailable";reward=-.1
        self.tick+=1
        return {"agent":agent,"action":action,"event":event,"reward":reward,"tick":self.tick,"terminated":self.terminated,"truncated":self.truncated}
    def snapshot(self):
        return {"seed":self.seed,"tick":self.tick,"delivered":self.delivered,"by_agent":dict(self.by_agent),"positions":{a:list(p) for a,p in self.pos.items()},"cargo":dict(self.cargo),"sources":[[list(p),t] for p,t in sorted(self.sources.items())],"terminated":self.terminated,"truncated":self.truncated}
def remember(memory,obs):
    # Latest observation only, per-agent; observations are never treated as eternal truth.
    for t in obs["tiles"]:memory[tuple(t["xy"])]=dict(t,tick=obs["tick"])
def plan(obs,memory,rng):
    """Same planner for reactive and memory arms; only observed tiles are traversable."""
    p=tuple(obs["position"]);peer={tuple(t["position"]) for t in obs["peers"]}
    tiles=dict(memory);remember(tiles,obs)
    if obs["cargo"] and tiles[p]["kind"]=="depot":return "deliver"
    if not obs["cargo"] and tiles[p]["kind"]=="source" and tiles[p]["stock"]:return "collect"
    routes={p:None};q=deque([p]);order=list(DIR);rng.shuffle(order)
    while q:
        here=q.popleft()
        for d in order:
            nxt=advance(here,d)
            if nxt not in routes and nxt in tiles and tiles[nxt]["kind"]!="wall" and nxt not in peer:
                routes[nxt]=routes[here] or d;q.append(nxt)
    if obs["cargo"]:
        targets=[x for x in routes if x!=p and tiles[x]["kind"]=="depot"]
    else:
        targets=[x for x in routes if x!=p and tiles[x]["kind"]=="source" and (tiles[x]["stock"] or obs["tick"]-tiles[x]["tick"]>=6)]
    if targets:return routes[targets[0]]
    frontier=[x for x in routes if x!=p and any(inside(advance(x,d)) and advance(x,d) not in tiles for d in DIR)]
    if frontier:return routes[frontier[0]]
    possible=[d for d in order if advance(p,d) in routes]
    return rng.choice(possible) if possible else "wait"
