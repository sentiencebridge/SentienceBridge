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
# Learned episode-level selector: train and calibrate on disjoint seen families.
models=[];pins=[]
for seed in (61002,61003):
 p=next(pathlib.Path(root).rglob(f'omega-v8-{seed}.pt'));pins.append((p,hashlib.sha256(p.read_bytes()).hexdigest()));m=Model8();m.load_state_dict(torch.load(p,weights_only=True));m.eval();models.append(m)
def features(rows,noise):
 a=logits(models[0],rows,noise);b=logits(models[1],rows,noise);z=(a[1]+b[1])/2
 p=z.softmax(-1);v,k=p.topk(2,dim=-1);ag=(a[1].argmax(-1)==b[1].argmax(-1)).float()
 x=torch.stack([v[:,0],v[:,0]-v[:,1],ag,(a[1].softmax(-1)-b[1].softmax(-1)).abs().sum(-1)],1).reshape(-1,4,4)
 feat=torch.cat([x.mean(1),x.min(1).values,x.max(1).values],1)
 return feat,(z.argmax(-1)==a[3]).reshape(-1,4).all(1).float()
def collect(seed,families,n):
 a=[features(episodes(seed+i,n,families),i) for i in range(3)];return torch.cat([q[0] for q in a]),torch.cat([q[1] for q in a])
reports=[]
for seed in (61002,61003):
 torch.manual_seed(seed)
 x,y=collect(seed+101000,train[:24],512);cx,cy=collect(seed+102000,train[24:],512)
 selector=nn.Sequential(nn.Linear(12,16),nn.Tanh(),nn.Linear(16,1));opt=torch.optim.Adam(selector.parameters(),lr=.01)
 for _ in range(220):
  loss=F.binary_cross_entropy_with_logits(selector(x).flatten(),y);opt.zero_grad();loss.backward();opt.step()
 with torch.no_grad():cp=selector(cx).flatten().sigmoid()
 def lower(k,n):
  if not n:return 0.
  z=1.96;p=k/n;return (p+z*z/(2*n)-z*((p*(1-p)+z*z/(4*n))/n)**.5)/(1+z*z/n)
 # Separate corrupted calibration stratum; conservative empirical Wilson screening.
 candidates=[t/100 for t in range(50,100,5) if int((cp[512:]>=t/100).sum())>=32 and lower(int(cy[512:][cp[512:]>=t/100].sum()),int((cp[512:]>=t/100).sum()))>=.90]
 threshold=min(candidates) if candidates else 1.1
 for noise in (0,1,2):
  tx,ty=features(episodes(seed+103000,512,held),noise)
  with torch.no_grad():p=selector(tx).flatten().sigmoid()
  k=p>=threshold
  r=dict(protocol='omega-v18',seed=seed,noise=noise,n=len(ty),accepted=int(k.sum()),correct_accepted=int(ty[k].sum()),all_correct=int(ty.sum()),brier=float(((p-ty)**2).mean()),threshold=threshold,cal_accepted=int((cp>=threshold).sum()),coverage_curve=[dict(t=t,accepted=int((p>=t).sum()),correct=int(ty[p>=t].sum())) for t in (.5,.7,.9,.95)],scope='seen-family train/calibration split; held-family test; single and double corrupted calibration strata; Wilson screen; not a formal post-selection guarantee')
  reports.append(r);print(json.dumps(r),flush=True)
for p,pin in pins:assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
pathlib.Path(out).write_text(json.dumps(reports,indent=2))
