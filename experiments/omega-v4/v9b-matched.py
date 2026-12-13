"""Matched V8/V9 ablations plus bounded active acquisition; no new training."""
import torch,sys,pathlib,hashlib,itertools,random,json
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
r8,r9,out=sys.argv[1:]
class Model8(nn.Module):
 def __init__(self):
  super().__init__()
  coords=torch.tensor(list(itertools.product(range(3),repeat=2)))
  delta=(coords[None,:,:]-coords[:,None,:])%3
  d=delta[:,:,0]*3+delta[:,:,1]
  self.register_buffer('delta',d)
  self.query=nn.Embedding(9,24);self.key=nn.Embedding(9,24)
  self.value=nn.Linear(9,9,bias=False)
 def forward(self,x):
  x=x.reshape(-1,9,10);b=x.size(0);valid=1-x[:,:,9];v=x[:,:,:9].argmax(-1)
  q=self.query(self.delta).reshape(81,24)
  k=self.key(self.delta).reshape(81,24)
  scores=(q@k.T)/24**.5
  mask=(valid[:,:,None]*valid[:,None,:]*(1-torch.eye(9,device=x.device))).reshape(b,81)
  weights=(scores[None]+(1-mask[:,None,:])*-1e4).softmax(-1)
  values=self.value(F.one_hot(self.delta[v[:,:,None],v[:,None,:]],9).float()).reshape(b,81,9)
  relative=(weights@values).reshape(b,9,9,9)
  offsets=self.delta[v,:][:,:,None,:].expand(-1,-1,9,-1)
  absolute=relative.gather(-1,offsets)
  return ((absolute*valid[:,:,None,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None,None]).reshape(b,81)

class Model9(nn.Module):
 def __init__(self):
  super().__init__()
  coords=torch.tensor(list(itertools.product(range(3),repeat=2)))
  delta=(coords[None,:,:]-coords[:,None,:])%3
  d=delta[:,:,0]*3+delta[:,:,1]
  self.register_buffer('delta',d)
  self.query=nn.Embedding(9,24);self.key=nn.Embedding(9,24)
  self.value=nn.Linear(9,9,bias=False)
 def forward(self,x):
  x=x.reshape(-1,9,10);b=x.size(0);valid=1-x[:,:,9];v=x[:,:,:9].argmax(-1)
  q=self.query(self.delta).reshape(81,24)
  k=self.key(self.delta).reshape(81,24)
  scores=(q@k.T)/24**.5
  mask=(valid[:,:,None]*valid[:,None,:]*(1-torch.eye(9,device=x.device))).reshape(b,81)
  weights=(scores[None]+(1-mask[:,None,:])*-1e4).softmax(-1)
  values=self.value(F.one_hot(self.delta[v[:,:,None],v[:,None,:]],9).float()).reshape(b,81,9)
  relative=(weights@values).reshape(b,9,9,9)
  offsets=self.delta[v,:][:,:,None,:].expand(-1,-1,9,-1)
  absolute=relative.gather(-1,offsets)
  # Robust aggregation of anchor predictions; drop one extreme per candidate.
  masked=absolute.masked_fill(valid[:,:,None,None]==0,float('nan'))
  return torch.nanmedian(masked,dim=1).values.nan_to_num(0).reshape(b,81)

matrices=[m for m in itertools.product(range(3),repeat=4) if (m[0]*m[3]-m[1]*m[2])%3];random.Random(61001).shuffle(matrices);held=matrices[36:]
def episode(rng):
 m=rng.choice(held);u,v=rng.randrange(3),rng.randrange(3);truth=[3*((m[0]*x+m[1]*y+u)%3)+(m[2]*x+m[3]*y+v)%3 for x,y in itertools.product(range(3),repeat=2)];return truth,rng.sample(range(9),5)
def encode(truth,support,noise=False):
 x=torch.zeros(9,10);x[:,9]=1
 for k,j in enumerate(support):x[j,9]=0;x[j,(truth[j]+int(noise and k==0))%9]=1
 return x.flatten()
@torch.no_grad()
def assess(model,episodes,noise=False):
 x=torch.stack([encode(t,s,noise) for t,s in episodes]);y=torch.tensor([t for t,s in episodes]);mask=torch.ones(len(episodes),9,dtype=torch.bool)
 for i,(_,s) in enumerate(episodes):mask[i,s]=False
 p=model(x).reshape(-1,9,9).argmax(-1);return int((p[mask]==y[mask]).sum())
@torch.no_grad()
def acquire(model,episodes,active):
 correct=0
 for truth,support in episodes:
  # Same 3 observations; reserve two fixed never-queried targets.
  seen=support[:3];pool=[j for j in range(9) if j not in seen];targets=pool[-2:];pool=pool[:-2]
  for k in range(2):
   logits=model(encode(truth,seen)[None]).reshape(9,9);p=logits.softmax(-1);entropy=-(p*p.clamp_min(1e-10).log()).sum(-1)
   q=max(pool,key=lambda j:(float(entropy[j]),-j)) if active else pool[0];pool.remove(q);seen.append(q)
  pred=model(encode(truth,seen)[None]).reshape(9,9).argmax(-1);correct+=sum(int(pred[j])==truth[j] for j in targets)
 return correct
reports=[]
for seed in (61002,61003):
 ev=[episode(random.Random(seed*1000+i)) for i in range(256)]
 fresh=[episode(random.Random(seed*3000+i)) for i in range(128)]
 arbitrary=[]
 for i in range(128):
  rng=random.Random(seed*4000+i);t=list(range(9));rng.shuffle(t);arbitrary.append((t,rng.sample(range(9),5)))
 for version,root,cls in [(8,r8,Model8),(9,r9,Model9)]:
  p=next(pathlib.Path(root).rglob(f'omega-v{version}-{seed}.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest();m=cls();m.load_state_dict(torch.load(p,weights_only=True));m.eval()
  r=dict(protocol='omega-v9b-matched',seed=seed,version=version,n=1024,clean=assess(m,ev),one_error=assess(m,ev,True),active=acquire(m,fresh,True),fixed=acquire(m,fresh,False),active_n=256,arbitrary=assess(m,arbitrary),arbitrary_n=512,checkpoint_hash=pin)
  assert hashlib.sha256(p.read_bytes()).hexdigest()==pin;reports.append(r);print(json.dumps(r),flush=True)
pathlib.Path(out).write_text(json.dumps(reports,indent=2))
