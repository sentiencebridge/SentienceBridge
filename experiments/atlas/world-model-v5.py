"""Atlas V5: test-then-update on delayed verified synthetic feedback.
Frozen recurrent features, per-stream ephemeral learned readout offset. Never train on private data."""
import torch,random,json,pathlib,sys,hashlib
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRU(1,16,batch_first=True);self.head=nn.Linear(16,1)
 def forward(self,x):return self.head(self.cell(x)[0]).squeeze(-1)
def streams(seed,n):
 rng=random.Random(seed);ys=[];ps=[]
 for _ in range(n):
  rates=rng.sample([.05,.25,.45,.55,.75,.95],3);a=rng.randrange(12,21);b=rng.randrange(30,40)
  p=[rates[int(t>=a)+int(t>=b)] for t in range(64)];ps.append(p);ys.append([float(rng.random()<q) for q in p])
 return torch.tensor(ys),torch.tensor(ps)
y,true=streams(5100,256);x=torch.cat([torch.full((len(y),1),.5),y[:,:-1]],1)[:,:,None]
reports=[]
for seed in (31,47,59):
 p=next(root.rglob(f'atlas-v4-{seed}.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest()
 m=Model();m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 with torch.no_grad():features=m.cell(x)[0];base=m.head(features).squeeze(-1)
 scores={}
 for mode in ('frozen','online_bias','online_readout'):
  w=torch.zeros(len(y),16);bias=torch.zeros(len(y));pred=[]
  for t in range(64):
   f=features[:,t];prob=(base[:,t]+bias+(w*f).sum(1)).sigmoid();pred.append(prob)
   # Reveal current outcome only AFTER predicting. Bounded ephemeral updates.
   if mode!='frozen':
    e=y[:,t]-prob;bias=(.96*bias+.15*e).clamp(-1.5,1.5)
    if mode=='online_readout':w=(.98*w+.08*e[:,None]*f).clamp(-.5,.5)
  pred=torch.stack(pred,1);q=1-(1-pred)**3;oracle=1-(1-true)**3
  regret=torch.maximum(oracle,torch.full_like(oracle,.8))-torch.where(q>.8,oracle,.8)
  scores[mode]={'brier':float(((pred-y)**2).mean()),'mae':float((pred-true).abs().mean()),'regret':float(regret.mean())}
 assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
 r={'seed':seed,'streams':len(y),'steps':64,'results':scores,'scope':'two hidden regime switches; chronological full synthetic feedback; no production weight updates'}
 reports.append(r);print(json.dumps(r),flush=True)
(out/'report.json').write_text(json.dumps(reports,indent=2))
