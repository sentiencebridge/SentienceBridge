"""Kronos V8: learned comparison of structured, replay-verified Hestia observations.
Independent synthetic episodes only. No persistent ingestion, authority or promotion."""
import sys,json,subprocess,math,torch
from pathlib import Path
from torch import nn
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v8.mjs')),sys.argv[1]],text=True,timeout=90))
def tensors(rows):
 return torch.tensor([r['features'] for r in rows]),torch.tensor([r['label'] for r in rows]),torch.tensor([r['length']-1 for r in rows])
splits={k:tensors(v) for k,v in data.items()}
class Reader(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.gru=nn.GRU(6,32,batch_first=True);self.head=nn.Sequential(nn.Linear(32 if kind=='sequence' else 6,32),nn.Tanh(),nn.Linear(32,3))
 def forward(self,x,length):
  j=torch.arange(len(x))
  return self.head(self.gru(x)[0][j,length] if self.kind=='sequence' else x[j,length])
def bound(e,n):
 if not n or e==n:return 1.
 lo,hi=0.,1.
 for _ in range(45):
  mid=(lo+hi)/2;tail=sum(math.comb(n,k)*mid**k*(1-mid)**(n-k) for k in range(e+1))
  if tail>.05:lo=mid
  else:hi=mid
 return hi
for seed in (8081,8082):
 for kind in ('last_only','sequence'):
  torch.manual_seed(seed);m=Reader(kind);opt=torch.optim.AdamW(m.parameters(),lr=.005);x,y,l=splits['train'];g=torch.Generator().manual_seed(seed+1)
  for step in range(1000):
   ids=torch.randint(len(x),(48,),generator=g);loss=nn.functional.cross_entropy(m(x[ids],l[ids]),y[ids]);opt.zero_grad();loss.backward();opt.step()
  @torch.no_grad()
  def evaluate(name,threshold=0.,ablate=False):
   x,y,l=splits[name]
   if ablate:
    x=x.clone();mask=x[:,:,2].bool();x[mask]=0
   p=m(x,l).softmax(-1);conf,pred=p.max(-1);keep=conf>=threshold;correct=pred==y;n=int(keep.sum());e=int((keep&~correct).sum())
   return dict(n=len(y),correct=int(correct.sum()),accepted=n,errors=e,upper=bound(e,n))
  options=[(t,evaluate('pilot',t)) for t in (.34,.5,.6,.7,.8,.9,.95)]
  eligible=[(t,r) for t,r in options if r['accepted']>=40 and r['errors']/r['accepted']<=.075]
  chosen=max(eligible,key=lambda p:p[1]['accepted'])[0] if eligible else None
  confirm=evaluate('confirm',chosen) if chosen is not None else None
  confirmed=bool(confirm and confirm['upper']<=.075)
  report=dict(protocol='kronos-v8',seed=seed,kind=kind,held=evaluate('held'),earlier_removed=evaluate('held',ablate=True),threshold=chosen,confirmation=confirm,confirmed=confirmed,selective_held=evaluate('held',chosen) if confirmed else None,authority=False,ingestion=False,scope='synthetic numeric comparison from real Hestia replay, unseen odd inputs; not language or frozen Eden replacement')
  print(json.dumps(report),flush=True)
