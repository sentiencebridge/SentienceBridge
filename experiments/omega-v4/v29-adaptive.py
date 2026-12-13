"""V12: frozen V8 selective prediction under fresh matched and shifted families."""
import torch,sys,pathlib,hashlib,itertools,random,json
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,out,prior_root=sys.argv[1:]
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
# Target-specific expected information gain through a noisy symmetric channel.
def marginal(p,j):return torch.zeros(9).scatter_add_(0,hyp[:,j],p)
def entropy(q):return float(-(q*q.clamp_min(1e-12).log()).sum())
def update(p,j,v,reliability):
 q=p*torch.where(hyp[:,j]==v,reliability,(1-reliability)/8);return q/q.sum()
def utility(p,j,target,r):
 q=marginal(p,j)*r+(1-marginal(p,j))*(1-r)/8
 return entropy(marginal(p,target))-sum(float(q[v])*entropy(marginal(update(p,j,v,r),target)) for v in range(9))
# Train a shared candidate scorer to imitate target utility from posterior summaries.
# Joint target/candidate probabilities are calculated from known task hypotheses.
def feat(p,j,target,r):
 joint=torch.zeros(81).scatter_add_(0,hyp[:,j]*9+hyp[:,target],p)
 return torch.cat((joint,torch.tensor([r])))
def richer(p,j,target,r,remaining):
 joint=feat(p,j,target,r);a=marginal(p,j);b=marginal(p,target)
 return torch.cat((joint,torch.tensor([entropy(a),entropy(b),float(a.max()),float(b.max()),len(remaining)/3]),a,b))
def fixture(row,obs,count,rng,channels=(.65,.85,.97)):
 values=torch.tensor([row[j] for j in obs])
 for k in rng.sample(range(5),count):values[k]=(values[k]+rng.randrange(1,9))%9
 missing=[j for j in range(9) if j not in obs];target=missing[-1];pool=missing[:-1]
 rel={j:r for j,r in zip(rng.sample(pool,len(pool)),channels)}
 response={j:row[j] if rng.random()<rel[j] else (row[j]+rng.randrange(1,9))%9 for j in pool}
 prior=(-2.1*(hyp[:,obs]!=values).sum(1).float()).softmax(0)
 return prior,target,pool,rel,response
# Stress-test preserved V22 policy under shifted observation reliabilities.
reports=[]
for seed in (61002,61003):
 source=next(pathlib.Path(prior_root).rglob(f'omega-v22-policy-{seed}.pt'));pin=hashlib.sha256(source.read_bytes()).hexdigest()
 policy=nn.Sequential(nn.Linear(82,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1));policy.load_state_dict(torch.load(source,weights_only=True));policy.eval()
 def run(rows,channels,count,seed2):
  rng=random.Random(seed2);results={m:[] for m in ('random','analytic','imitation')}
  for row,obs in rows:
   prior,target,pool0,rel,response=fixture(row,obs,count,rng,channels)
   for mode,a in results.items():
    p=prior.clone();pool=pool0[:]
    for _ in range(2):
     if mode=='random':j=rng.choice(pool)
     elif mode=='analytic':j=max(pool,key=lambda j:utility(p,j,target,rel[j]))
     else:
      with torch.no_grad():j=pool[int(policy(torch.stack([feat(p,k,target,rel[k]) for k in pool])).flatten().argmax())]
     pool.remove(j);p=update(p,j,response[j],rel[j])
    q=marginal(p,target);a.append((float(q.max()),int(q.argmax())==row[target],float(((q-F.one_hot(torch.tensor(row[target]),9))**2).sum())))
  return results
 for count in (1,2):
  cal=run(episodes(seed+190001,256,train),(.65,.85,.97),count,seed+190002)
  noisycal=run(episodes(seed+200001,256,train),(.35,.55,.75),count,seed+200002)
  reliablecal=run(episodes(seed+200003,256,train),(.8,.9,.99),count,seed+200004)
  thresholds={};robust={};conditional={}
  for mode,rs in cal.items():
   choices=[]
   for t in (.5,.6,.7,.8,.85,.9,.93,.95,.97,.99):
    kept=[x for x in rs if x[0]>=t]
    if len(kept)>=16 and sum(x[1] for x in kept)/len(kept)>=.95:choices.append(t)
   thresholds[mode]=min(choices,default=1.01)
   robust_choices=[]
   for t in (.5,.6,.7,.8,.85,.9,.93,.95,.97,.99):
    groups=[[x for x in rs if x[0]>=t] for rs in (cal[mode],noisycal[mode],reliablecal[mode])]
    if all(len(g)>=16 and sum(x[1] for x in g)/len(g)>=.95 for g in groups):robust_choices.append(t)
   robust[mode]=min(robust_choices,default=1.01)
   for label,group in [('matched',cal),('noisy',noisycal),('reliable',reliablecal)]:
    candidates=[]
    for t in (.5,.6,.7,.8,.85,.9,.93,.95,.97,.99):
     kept=[x for x in group[mode] if x[0]>=t]
     if len(kept)>=16 and sum(x[1] for x in kept)/len(kept)>=.95:candidates.append(t)
    conditional[mode,label]=min(candidates,default=1.01)
  for label,channels in [('matched',(.65,.85,.97)),('noisy',(.35,.55,.75)),('reliable',(.8,.9,.99))]:
   rs=run(episodes(seed+210005,256,held),channels,count,seed+210006);results={}
   for mode,v in rs.items():
    kept=[x for x in v if x[0]>=thresholds[mode]]
    results[mode]=dict(correct=sum(x[1] for x in v),accepted=len(kept),correct_accepted=sum(x[1] for x in kept),brier=sum(x[2] for x in v)/len(v),threshold=thresholds[mode])
   for mode,v in rs.items():
    kept=[x for x in v if x[0]>=robust[mode]];results[mode+'_robust']=dict(correct=sum(x[1] for x in v),accepted=len(kept),correct_accepted=sum(x[1] for x in kept),brier=sum(x[2] for x in v)/len(v),threshold=robust[mode])
   for mode,v in rs.items():
    t=conditional[mode,label];kept=[x for x in v if x[0]>=t];results[mode+'_conditional']=dict(correct=sum(x[1] for x in v),accepted=len(kept),correct_accepted=sum(x[1] for x in kept),threshold=t,brier=sum(x[2] for x in v)/len(v))
   r=dict(protocol='omega-v29',seed=seed,corruption=count,shift=label,n=256,results=results,scope='frozen V22 policy; thresholds selected on separate synthetic training families; conditional calibration with supplied known channel group vs worst-group empirical calibration on separate training families; no distribution-free guarantee')
   reports.append(r);print(json.dumps(r),flush=True)
 assert pin==hashlib.sha256(source.read_bytes()).hexdigest()
for p,pin in pins:assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
pathlib.Path(out).write_text(json.dumps(reports,indent=2))
