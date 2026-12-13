"""Atlas V3: stochastic action outcomes and risk-aware counterfactual planning."""
import random,sys,pathlib,json,torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
N=6;A=[(1,0),(-1,0),(0,1),(0,-1)]
def valid(w,p):
 x,y=divmod(p,N);axis,wall,gap=w
 return (x if axis==0 else y)!=wall or (y if axis==0 else x)==gap
def cand(p,a):
 x,y=divmod(p,N);dx,dy=A[a];x+=dx;y+=dy
 return x*N+y if 0<=x<N and 0<=y<N else None
def probs(w,p,a,slip):
 q=cand(p,a);q=p if q is None or not valid(w,q) else q
 return [(p,1.)] if q==p else [(q,1-slip),(p,slip)]
def feat(w,p,a,slip):
 return [float(cand(p,b) is None or not valid(w,cand(p,b))) for b in range(4)]+[float(a==b) for b in range(4)]+[slip]
train=[(0,2,1),(0,3,4),(1,2,2),(1,3,3)]
held=[(0,2,0),(0,3,5),(1,2,4),(1,3,1),(0,4,2),(1,1,5)]
def rows(ws,slips):
 return [(w,p,a,s) for w in ws for p in range(36) if valid(w,p) for a in range(4) for s in slips]
tr=rows(train,[.1,.3,.5]);te=rows(held,[.2,.4])
def mat(rs):
 return torch.tensor([feat(*r) for r in rs]),torch.tensor([sum(t for q,t in probs(*r) if q!=r[1]) for r in rs])
x,y=mat(tr);ex,ey=mat(te)
def policy(w,g,s,table,horizon=12):
 v=[float(p==g) for p in range(36)];actions=[]
 for _ in range(horizon):
  nv=v[:];act=[0]*36
  for p in range(36):
   if p==g or not valid(w,p):continue
   scores=[]
   for a in range(4):
    q=cand(p,a);q=p if q is None else q
    prob=table.get((w,p,a,s),0.)
    scores.append(prob*v[q]+(1-prob)*v[p])
   act[p]=max(range(4),key=lambda a:scores[a]);nv[p]=scores[act[p]]
  v=nv;actions.append(act)
 return actions
reports=[]
for seed in (31,47,59):
 torch.manual_seed(seed);rng=random.Random(seed+4000)
 models=[]
 for k in range(3):
  m=nn.Sequential(nn.Linear(9,24),nn.Tanh(),nn.Linear(24,1));o=torch.optim.Adam(m.parameters(),lr=.01)
  for i in range(220):
   idx=torch.randint(len(x),(128,));target=torch.bernoulli(y[idx]);loss=F.binary_cross_entropy_with_logits(m(x[idx]).flatten(),target);o.zero_grad();loss.backward();o.step()
  models.append(m)
 with torch.no_grad():pred=torch.stack([m(ex).flatten().sigmoid() for m in models]);mean=pred.mean(0);std=pred.std(0,unbiased=False)
 # Known geometry constrains impossible motions; probabilities otherwise learned.
 mean=mean.masked_fill(ey==0,0);lo=(mean-std).clamp(0,1).masked_fill(ey==0,0)
 tables={'learned':dict(zip(te,mean.tolist())),'conservative':dict(zip(te,lo.tolist())),'oracle':dict(zip(te,ey.tolist()))}
 episodes=[]
 for w in held:
  axis,wall,gap=w;l=[p for p in range(36) if valid(w,p) and divmod(p,N)[axis]<wall];r=[p for p in range(36) if valid(w,p) and divmod(p,N)[axis]>wall]
  for i in range(24):episodes.append((w,rng.choice(l),rng.choice(r),[.2,.4][i%2],[rng.random() for _ in range(12)]))
 scores={}
 for mode,table in tables.items():
  done=0
  for w,p,g,s,draws in episodes:
   pol=policy(w,g,s,table)
   for i,u in enumerate(draws):
    a=pol[11-i][p];q=cand(p,a)
    if q is not None and valid(w,q) and u>=s:p=q
    if p==g:done+=1;break
  scores[mode]=done
 r={'seed':seed,'mae':float((mean-ey).abs().mean()),'mean_ensemble_std':float(std.mean()),'episodes':len(episodes),'success':scores,'scope':'observed slip parameter, known occupancy, synthetic stochastic worlds; paired random draws; no real-world authority'}
 print(json.dumps(r),flush=True);reports.append(r);torch.save([m.state_dict() for m in models],out/f'atlas-v3-{seed}.pt')
(out/'report.json').write_text(json.dumps(reports,indent=2))
