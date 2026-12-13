"""Atlas V1: bounded neural action-conditioned world model. Synthetic grid only."""
import itertools,random,json,pathlib,sys,torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
N=6;A=[(1,0),(-1,0),(0,1),(0,-1)]
def valid(c,p):
 x,y=divmod(p,N);return x!=2 or y==c
def env(c,p,a):
 x,y=divmod(p,N);dx,dy=A[a];xx,yy=x+dx,y+dy
 return xx*N+yy if 0<=xx<N and 0<=yy<N and valid(c,xx*N+yy) else p
def features(c,p,a):
 return torch.cat([F.one_hot(c,N),F.one_hot(p,N*N),F.one_hot(a,4)],-1).float()
rows=[(c,p,a,env(c,p,a)) for c in (1,4) for p in range(N*N) if valid(c,p) for a in range(4)]
data=torch.tensor(rows);x=features(*data[:,:3].T);y=data[:,3]
def dist(p,g):return sum(abs(a-b) for a,b in zip(divmod(p,N),divmod(g,N)))
def choose(pred,c,p,g,mode):
 if mode=='greedy':return min(range(4),key=lambda a:dist(pred(c,p,a),g))
 queue=[(p,[])];seen={p}
 for s,path in queue:
  if s==g:return path[0] if path else 0
  if len(path)>=12:continue
  for a in range(4):
   t=pred(c,s,a)
   if t not in seen:seen.add(t);queue.append((t,path+[a]))
 return min(range(4),key=lambda a:dist(pred(c,p,a),g))
reports=[]
for seed in (31,47,59):
 torch.manual_seed(seed);rng=random.Random(seed+2000)
 model=nn.Sequential(nn.Linear(46,64),nn.ReLU(),nn.Linear(64,36))
 opt=torch.optim.Adam(model.parameters(),lr=.008)
 for _ in range(250):
  i=torch.randint(len(x),(64,));loss=F.cross_entropy(model(x[i]),y[i]);opt.zero_grad();loss.backward();opt.step()
 with torch.no_grad():preds=model(x).argmax(-1);table={(c,p,a):int(t) for (c,p,a,_),t in zip(rows,preds)}
 def predicted(c,p,a):return table.get((c,p,a),p)
 episodes=[(c,rng.choice([p for p in range(12) if valid(c,p)]),rng.choice(list(range(18,36)))) for c in (1,4) for _ in range(64)]
 rollout=[0]*5
 for c,p,g in episodes:
  actual=guess=p
  for i in range(5):
   a=rng.randrange(4);actual=env(c,actual,a);guess=predicted(c,guess,a);rollout[i]+=int(actual==guess)
 scores={}
 for mode in ('random','greedy','learned_plan','oracle_plan'):
  successes=steps=0
  for c,p,g in episodes:
   for step in range(1,25):
    a=rng.randrange(4) if mode=='random' else choose(env if mode=='oracle_plan' else predicted,c,p,g,'greedy' if mode=='greedy' else 'plan')
    p=env(c,p,a)
    if p==g:successes+=1;steps+=step;break
  scores[mode]={'successes':successes,'n':len(episodes),'successful_steps':steps}
 r={'seed':seed,'transition_correct':int((preds==y).sum()),'transition_n':len(y),'rollout_correct':rollout,'rollout_n':len(episodes),'planning':scores,'scope':'training transition combinations reused; fresh episode sequences; not unseen environments'}
 print(json.dumps(r),flush=True);reports.append(r);torch.save(model.state_dict(),out/f'atlas-v1-{seed}.pt')
(out/'report.json').write_text(json.dumps(reports,indent=2))
