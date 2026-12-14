"""V9: question-conditioned attention over replay verified Hestia episodes.
Supervised event addressing; learned relation head. No persistent ingestion."""
import sys,json,subprocess,math,torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v9.mjs')),sys.argv[1]],text=True,timeout=90))
def tensors(rows):
 return torch.tensor([r['features'] for r in rows]),torch.tensor([r['question'] for r in rows]),torch.tensor([r['label'] for r in rows])
splits={k:tensors(v) for k,v in data.items()}
class Reader(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.key=nn.Embedding(6,16);self.query=nn.Embedding(6,16);self.head=nn.Sequential(nn.Linear(6,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,3))
 def forward(self,x,q,ablate=False):
  keys=self.key(x[:,:,2].long());scores=self.query(q[:,:2])@keys.transpose(1,2)/4
  weights=scores.softmax(-1)
  if self.kind=='oracle':weights=F.one_hot(q[:,:2],6).float()
  if self.kind=='last_only':weights=F.one_hot(torch.full_like(q[:,:2],5),6).float()
  v=weights@x[:,:,:2]
  if ablate:v=v.clone();v[:,0]=0
  # Question selects plant; learned comparison uses both values and their difference.
  v=v.gather(2,q[:,2,None,None].expand(-1,2,1)).squeeze(-1)
  a,b=v[:,0],v[:,1];d=b-a
  z=self.head(torch.stack((a,b,d,d.abs(),d.square(),q[:,2].float()),1))
  return z,scores
def bound(e,n):
 if not n or e==n:return 1.
 lo,hi=0.,1.
 for _ in range(45):
  mid=(lo+hi)/2;tail=sum(math.comb(n,k)*mid**k*(1-mid)**(n-k) for k in range(e+1))
  if tail>.05:lo=mid
  else:hi=mid
 return hi
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
for seed in (9091,9092):
 for kind in ('last_only','attention','oracle'):
  torch.manual_seed(seed);m=Reader(kind);opt=torch.optim.AdamW(m.parameters(),lr=.004);x,q,y=splits['train'];g=torch.Generator().manual_seed(seed+1)
  for step in range(1800):
   ids=torch.randint(len(x),(48,),generator=g);z,s=m(x[ids],q[ids]);loss=F.cross_entropy(z,y[ids])
   if kind=='attention':loss+=.5*F.cross_entropy(s.reshape(-1,6),q[ids,:2].flatten())
   opt.zero_grad();loss.backward();opt.step()
  @torch.no_grad()
  def evaluate(name,threshold=0.,ablate=False):
   x,q,y=splits[name];z,s=m(x,q,ablate);p=z.softmax(-1);conf,pred=p.max(-1);keep=conf>=threshold;correct=pred==y;n=int(keep.sum());e=int((keep&~correct).sum())
   return dict(n=len(y),correct=int(correct.sum()),accepted=n,errors=e,upper=bound(e,n),retrieval_both=int((s.argmax(-1)==q[:,:2]).all(1).sum()) if kind=='attention' else None)
  options=[(t,evaluate('pilot',t)) for t in (.34,.5,.6,.7,.8,.9,.95,.98)]
  eligible=[(t,r) for t,r in options if r['accepted']>=40 and r['errors']/r['accepted']<=.075]
  chosen=max(eligible,key=lambda p:p[1]['accepted'])[0] if eligible else None
  confirm=evaluate('confirm',chosen) if chosen is not None else None
  confirmed=bool(confirm and confirm['upper']<=.075)
  report=dict(protocol='kronos-v9',seed=seed,kind=kind,held=evaluate('held'),earlier_removed=evaluate('held',ablate=True),threshold=chosen,confirmation=confirm,confirmed=confirmed,selective_held=evaluate('held',chosen) if confirmed else None,authority=False,ingestion=False,scope='structured numeric time query, supervised event addressing, explicit difference feature; synthetic episodes only')
  print(json.dumps(report),flush=True)
  torch.save(dict(state=m.state_dict(),kind=kind,seed=seed),out/f'{kind}-{seed}.pt')
