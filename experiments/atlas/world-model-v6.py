"""Atlas V6: delayed, missing and noisy synthetic feedback; compare bounded robust updates."""
import torch,random,json,pathlib,sys,hashlib
from torch import nn
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRU(1,16,batch_first=True);self.head=nn.Linear(16,1)
rng=random.Random(6100);n,T=256,64
ps=[];ys=[]
for i in range(n):
 rates=rng.sample([.05,.25,.45,.55,.75,.95],3);a=rng.randrange(12,21);b=rng.randrange(30,40)
 p=[rates[int(t>=a)+int(t>=b)] for t in range(T)];ps.append(p);ys.append([float(rng.random()<q) for q in p])
y=torch.tensor(ys);true=torch.tensor(ps)
g=torch.Generator().manual_seed(6101)
available=torch.rand(n,T,generator=g)<.65;flipped=torch.rand(n,T,generator=g)<.15
labels=torch.where(flipped,1-y,y);trusted=torch.rand(n,T,generator=g)<.45
# Trusted labels are independently verified; unverified labels can be wrong.
labels=torch.where(trusted,y,labels);delay=3
x=torch.full((n,T),.5)
for t in range(delay,T):x[:,t]=torch.where(available[:,t-delay],labels[:,t-delay],.5)
reports=[]
for seed in (31,47,59):
 p=next(root.rglob(f'atlas-v4-{seed}.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest()
 m=Model();m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 with torch.no_grad():f=m.cell(x[:,:,None])[0];base=m.head(f).squeeze(-1)
 scores={}
 for mode in ('frozen','naive','verified_weighted'):
  w=torch.zeros(n,16);bias=torch.zeros(n);pred=[]
  for t in range(T):
   if t>=delay and mode!='frozen':
    j=t-delay;weight=available[:,j].float()
    if mode=='verified_weighted':weight=weight*torch.where(trusted[:,j],1.,.15)
    error=(labels[:,j]-pred[j])*weight
    bias=(.98*bias+.15*error).clamp(-1.5,1.5);w=(.99*w+.08*error[:,None]*f[:,j]).clamp(-.5,.5)
   pred.append((base[:,t]+bias+(w*f[:,t]).sum(1)).sigmoid())
  pred=torch.stack(pred,1);q=1-(1-pred)**3;oracle=1-(1-true)**3
  regret=torch.maximum(oracle,torch.full_like(oracle,.8))-torch.where(q>.8,oracle,.8)
  scores[mode]={'brier':float(((pred-y)**2).mean()),'mae':float((pred-true).abs().mean()),'regret':float(regret.mean())}
 assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
 r={'seed':seed,'n':n*T,'delay':delay,'available':int(available.sum()),'wrong_available':int((available&(labels!=y)).sum()),'results':scores}
 reports.append(r);print(json.dumps(r),flush=True)
(out/'report.json').write_text(json.dumps(reports,indent=2))
