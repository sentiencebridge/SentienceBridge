"""V12: frozen V8 selective prediction under fresh matched and shifted families."""
import torch,sys,pathlib,hashlib,itertools,random,json
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,out=sys.argv[1:]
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


matrices=[m for m in itertools.product(range(3),repeat=4) if (m[0]*m[3]-m[1]*m[2])%3];random.Random(61001).shuffle(matrices);train,held=matrices[:36],matrices[36:]
def episodes(seed,n,families):
 rng=random.Random(seed);rows=[]
 for _ in range(n):
  m=rng.choice(families);u,v=rng.randrange(3),rng.randrange(3);t=[3*((m[0]*x+m[1]*y+u)%3)+(m[2]*x+m[3]*y+v)%3 for x,y in itertools.product(range(3),repeat=2)];rows.append((t,rng.sample(range(9),5)))
 return rows
@torch.no_grad()
def logits(m,rows,noise):
 x=torch.zeros(len(rows),9,10);x[:,:,9]=1;y=torch.tensor([t for t,s in rows]);mask=torch.ones(len(rows),9,dtype=torch.bool)
 for i,(t,s) in enumerate(rows):
  for k,j in enumerate(s):x[i,j,9]=0;x[i,j,(t[j]+int(k<noise)*(1+(j+k)%8))%9]=1;mask[i,j]=False
 raw=m(x.flatten(1)).reshape(-1,9,9)
 votes=[raw];errs=[]
 for k in range(5):
  z=x.clone()
  for i,(_,s) in enumerate(rows):z[i,s[k]]=0;z[i,s[k],9]=1
  pred=m(z.flatten(1)).reshape(-1,9,9);votes.append(pred)
  ids=torch.tensor([ss[k] for _,ss in rows]);obs=x[torch.arange(len(rows)),ids,:9].argmax(-1);errs.append(-pred[torch.arange(len(rows)),ids].log_softmax(-1).gather(1,obs[:,None]).squeeze(1))
 stack=torch.stack(votes[1:],1);bad=torch.stack(errs,1).argmax(1);chosen=stack[torch.arange(len(rows)),bad];return raw[mask],torch.stack(votes).mean(0)[mask],chosen[mask],y[mask]
# Compare frozen neural reconstruction with nearest consistent affine hypothesis.
# Full hypothesis family is public task structure, not a learned representation.
hyp=torch.tensor([ [3*((a*x+b*y+u)%3)+(c*x+d*y+v)%3 for x,y in itertools.product(range(3),repeat=2)] for a,b,c,d in matrices for u,v in itertools.product(range(3),repeat=2)])
models=[];pins=[]
for seed in (61002,61003):
 p=next(pathlib.Path(root).rglob(f'omega-v8-{seed}.pt'));pins.append((p,hashlib.sha256(p.read_bytes()).hexdigest()));m=Model8();m.load_state_dict(torch.load(p,weights_only=True));m.eval();models.append(m)
# Bounded acquisition of additional verified synthetic evidence.
# All hypotheses get nonzero likelihood even if the nearest hypothesis is unique.
def posterior(idx,values,verified):
 d=(hyp[:,idx]!=values).float()
 logp=(d*torch.tensor(-2.1)).sum(1)
 if verified:
  for j,v in verified:logp[hyp[:,j]!=v]=-1e9
 return logp.softmax(0)
def gain(p,j):
 q=torch.zeros(9).scatter_add_(0,hyp[:,j],p);return float(-(q*q.clamp_min(1e-12).log()).sum())
reports=[]
for seed in (61002,61003):
 for count in (0,1,2):
  rng=random.Random(seed+120000);rows=episodes(seed+120001,256,held)
  results={m:dict(correct=0,accepted=0,correct_accepted=0,queries=0) for m in ('none','random','entropy')}
  for row,obs in rows:
   values=torch.tensor([row[j] for j in obs])
   for k in rng.sample(range(5),count):values[k]=(values[k]+rng.randrange(1,9))%9
   missing=[j for j in range(9) if j not in obs]
   target=missing[-1];choices=missing[:-1]
   for mode in results:
    verified=[];pool=choices[:];p=posterior(obs,values,verified)
    for _ in range(2 if mode!='none' else 0):
     j=max(pool,key=lambda j:gain(p,j)) if mode=='entropy' else random.Random(seed+sum(row)+len(verified)).choice(pool)
     pool.remove(j);verified.append((j,row[j]));p=posterior(obs,values,verified)
    q=torch.zeros(9).scatter_add_(0,hyp[:,target],p);pred=int(q.argmax());ok=pred==row[target];accepted=float(q.max())>=.9
    a=results[mode];a['correct']+=ok;a['accepted']+=accepted;a['correct_accepted']+=ok and accepted;a['queries']+=len(verified)
  r=dict(protocol='omega-v20',seed=seed,corruption=count,n=len(rows),results=results,scope='known affine family, synthetic verified observations, target never queried, fixed likelihood assumption; symbolic active acquisition')
  reports.append(r);print(json.dumps(r),flush=True)
for p,pin in pins:assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
pathlib.Path(out).write_text(json.dumps(reports,indent=2))
