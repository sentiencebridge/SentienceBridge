"""Eden V2: limited factual communication and deterministic resource relocation."""
import random
from collections import deque
from world_v1 import World,AGENTS,START,DEPOT,WALLS,SIZE,DIR,ACTIONS,LIMIT,TARGET,inside,advance,distance,remember,plan
CHANGES=(36,72)
MESSAGE_TTL=12
class WorldV2(World):
    def __init__(self,seed,dynamic=True):
        super().__init__(seed)
        if type(dynamic) is not bool:raise ValueError("invalid dynamics")
        self.dynamic=dynamic;self.inbox={a:None for a in AGENTS};self.sent=0;self.relocations=0
    def observe(self,agent):
        o=super().observe(agent);o["version"]=2
        msg=self.inbox[agent]
        o["message"]=None if msg is None or self.tick-msg["tick"]>MESSAGE_TTL else {"sender":msg["sender"],"tick":msg["tick"],"tile":dict(msg["tile"],xy=list(msg["tile"]["xy"]))}
        return o
    def step(self,agent,action,share=None):
        if self.terminated or self.truncated:raise RuntimeError("episode ended")
        if agent!=self.active or type(action) is not str or action not in ACTIONS:raise ValueError("invalid proposal")
        obs=self.observe(agent);msg=None
        if share is not None:
            if type(share) is not list or len(share)!=2 or any(type(x) is not int for x in share):raise ValueError("invalid share")
            tile=next((t for t in obs["tiles"] if t["xy"]==share and t["kind"] in ("source","floor")),None)
            if tile is None:raise ValueError("share requires directly observed resource or floor")
            msg={"sender":agent,"tick":self.tick,"tile":tile}
        result=super().step(agent,action)
        if msg:
            peer=next(a for a in AGENTS if a!=agent);self.inbox[peer]=msg;self.sent+=1
        if self.dynamic and self.tick in CHANGES and not self.terminated:
            eligible=[(x,y) for y in range(SIZE) for x in range(SIZE) if (x,y) not in WALLS and (x,y) not in (*START,DEPOT) and distance((x,y),DEPOT)>=3 and (x,y) not in self.sources]
            self.sources={q:self.tick for q in random.Random(self.seed*1000+self.tick).sample(eligible,5)}
            self.relocations+=1
        return dict(result,share=share)
    def snapshot(self):
        import copy
        return dict(super().snapshot(),dynamic=self.dynamic,messages=copy.deepcopy(self.inbox),sent=self.sent,relocations=self.relocations)
def incorporate(memory,obs,communication):
    """Messages are timestamped observations, never commands; local evidence wins."""
    msg=obs.get("message") if communication else None
    if msg and 0<=obs["tick"]-msg["tick"]<=MESSAGE_TTL:
        t=msg["tile"];q=tuple(t["xy"])
        if q not in memory or msg["tick"]>memory[q]["tick"]:
            memory[q]=dict(t,tick=msg["tick"],origin=msg["sender"])
    for t in obs["tiles"]:memory[tuple(t["xy"])]=dict(t,tick=obs["tick"],origin=obs["agent"])
def choose_share(obs,prior):
    """One observed tile per action. Prefer changed or newly found source information."""
    choices=[]
    for t in obs["tiles"]:
        if t["kind"] not in ("source","floor"):continue
        old=prior.get(tuple(t["xy"]))
        if t["kind"]=="source" and (old is None or old["kind"]!="source" or old["stock"]!=t["stock"]):priority=0
        elif old and old["kind"]=="source" and t["kind"]=="floor":priority=0
        elif t["kind"]=="source" and obs["tick"]-old["tick"]>=4:priority=1
        else:continue
        choices.append((priority,t["xy"]))
    return min(choices)[1] if choices else None
def adaptive_plan(obs,memory,rng,ttl=24):
    """Retain known terrain but expire stale resource beliefs; revisit old tiles."""
    p=tuple(obs["position"]);peer={tuple(t["position"]) for t in obs["peers"]}
    tiles={q:dict(t) for q,t in memory.items()}
    remember(tiles,obs)
    for q,t in tiles.items():
        if t["kind"]=="source" and obs["tick"]-t["tick"]>ttl:t["kind"]="floor";t["stock"]=0
    if obs["cargo"] and tiles[p]["kind"]=="depot":return "deliver"
    if not obs["cargo"] and tiles[p]["kind"]=="source" and tiles[p]["stock"]:return "collect"
    routes={p:None};q=deque([p]);order=list(DIR);rng.shuffle(order)
    while q:
        here=q.popleft()
        for d in order:
            nxt=advance(here,d)
            if nxt not in routes and nxt in tiles and tiles[nxt]["kind"]!="wall" and nxt not in peer:
                routes[nxt]=routes[here] or d;q.append(nxt)
    if obs["cargo"]:targets=[x for x in routes if x!=p and tiles[x]["kind"]=="depot"]
    else:targets=[x for x in routes if x!=p and tiles[x]["kind"]=="source" and (tiles[x]["stock"] or obs["tick"]-tiles[x]["tick"]>=6)]
    if targets:return routes[targets[0]]
    frontier=[x for x in routes if x!=p and any(inside(advance(x,d)) and advance(x,d) not in tiles for d in DIR)]
    if frontier:return routes[frontier[0]]
    candidates=[x for x in routes if x!=p]
    if candidates:return routes[min(candidates,key=lambda x:tiles[x]["tick"])]
    return "wait"
