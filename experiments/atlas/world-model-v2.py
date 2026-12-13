"""Atlas V2: transfer learned local dynamics into unseen wall configurations."""
import random,json,pathlib,sys,torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
N=6;A=[(1,0),(-1,0),(0,1),(0,-1)]
def valid(w,p):
 x,y=divmod(p,N);axis,wall,gap=w
 return (x if axis==0 else y)!=wall or (y if axis==0 else x)==gap
def candidate(p,a):
 x,y=divmod(p,N);dx,dy=A[a];x+=dx;y+=dy
 return x*N+y if 0<=x<N and 0<=y<N else None
def features(w,p,a):
 # Local occupancy is observable state, not the label or transition function.
 blocked=[float(candidate(p,b) is None or not valid(w,candidate(p,b))) for b in range(4)]
 return blocked+[float(a==b) for b in range(4)]
def env(w,p,a):
 q=candidate(p,a);return p if q is None or not valid(w,q) else q
def rows(worlds):
 return [(w,p,a) for w in worlds for p in range(36) if valid(w,p) for a in range(4)]
train=[(0,2,1),(0,3,4),(1,2,2),(1,3,3)]
held=[(0,2,0),(0,3,5),(1,2,4),(1,3,1),(0,4,2),(1,1,5)]
assert not set(train)&set(held)
tr=rows(train);te=rows(held)
def matrix(rr):return torch.tensor([features(*r) for r in rr]),torch.tensor([int(env(*r)!=r[1]) for r in rr])
x,y=matrix(tr);ex,ey=matrix(te)
def dist(p,g):return sum(abs(a-b) for a,b in zip(divmod(p,N),divmod(g,N)))
def plan(pred,w,p,g,greedy=False):
 if greedy:return min(range(4),key=lambda a:dist(pred(w,p,a),g))
 queue=[(p,[])];seen={p}
 for s,path in queue:
  if s==g:return path[0] if path else 0
  if len(path)>=16:continue
  for a in range(4):
   t=pred(w,s,a)
   if t not in seen:seen.add(t);queue.append((t,path+[a]))
 return 0
reports=[]
for seed in (31,47,59):
 torch.manual_seed(seed);rng=random.Random(seed+3000);m=nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,2));o=torch.optim.Adam(m.parameters(),lr=.01)
 for _ in range(200):
  i=torch.randint(len(x),(64,));loss=F.cross_entropy(m(x[i]),y[i]);o.zero_grad();loss.backward();o.step()
 with torch.no_grad():p=m(ex).argmax(-1);table={r:int(t) for r,t in zip(te,p)}
 def predict(w,s,a):
  t=candidate(s,a);return t if table.get((w,s,a),0) and t is not None else s
 episodes=[]
 for w in held:
  axis,wall,gap=w;left=[p for p in range(36) if valid(w,p) and divmod(p,N)[axis]<wall];right=[p for p in range(36) if valid(w,p) and divmod(p,N)[axis]>wall]
  for _ in range(32):episodes.append((w,rng.choice(left),rng.choice(right)))
 scores={}
 for mode in ('greedy','learned','oracle'):
  correct=steps=0
  for w,s,g in episodes:
   for i in range(1,33):
    s=env(w,s,plan(env if mode=='oracle' else predict,w,s,g,mode=='greedy'))
    if s==g:correct+=1;steps+=i;break
  scores[mode]=[correct,steps]
 r={'seed':seed,'held_worlds':len(held),'held_transitions_correct':int((p==ey).sum()),'held_transitions_n':len(ey),'episodes':len(episodes),'planning':scores,'scope':'unseen map layouts, known local occupancy and deterministic movement; no hidden world inference'}
 print(json.dumps(r),flush=True);reports.append(r);torch.save(m.state_dict(),out/f'atlas-v2-{seed}.pt')
(out/'report.json').write_text(json.dumps(reports,indent=2))
