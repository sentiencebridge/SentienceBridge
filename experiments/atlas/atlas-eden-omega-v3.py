"""Bounded Atlas/Eden/Omega chain with frozen checkpoints and delayed synthetic feedback."""
import sys,pathlib,hashlib,json,random,itertools,torch
from torch import nn
torch.set_num_threads(2)
root=pathlib.Path(sys.argv[1]);atlas=pathlib.Path(sys.argv[2]);sys.path.insert(0,str(root))
from core_prototype_loader import Core
class Atlas(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRU(1,16,batch_first=True);self.head=nn.Linear(16,1)
 def forward(self,x):return self.head(self.cell(x)[0]).squeeze(-1).sigmoid()
c=Core();m=Atlas();p=next(atlas.rglob('atlas-v4-31.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest();m.load_state_dict(torch.load(p,weights_only=True));m.eval()
rng=random.Random(66001);n,T=64,48
matrices=[q for q in itertools.product(range(3),repeat=4) if (q[0]*q[3]-q[1]*q[2])%3]
random.Random(61001).shuffle(matrices);held=matrices[36:]
x=torch.zeros(n*T,9,10);x[:,:,9]=1;targets=[];truth=[];feedback=[]
for i in range(n):
 rates=rng.sample([.2,.4,.6,.8],2);switch=rng.randrange(16,33)
 for j in range(T):
  k=i*T+j;a,b,d,e=rng.choice(held);u,v=rng.randrange(3),rng.randrange(3)
  values=[3*((a*s+b*t+u)%3)+(d*s+e*t+v)%3 for s,t in itertools.product(range(3),repeat=2)]
  obs=rng.sample(range(9),5);target=rng.choice([q for q in range(9) if q not in obs]);clean=int(rng.random()<rates[int(j>=switch)])
  for z,h in enumerate(obs):x[k,h,9]=0;x[k,h,(values[h]+int(not clean and z==0))%9]=1
  targets.append(target);truth.append(values[target]);feedback.append(clean)
with torch.no_grad():
 raw=c.omega(x.flatten(1)).reshape(-1,9,9)[torch.arange(n*T),torch.tensor(targets)]
 correct=(raw.argmax(-1)==torch.tensor(truth)).reshape(n,T)
 fb=torch.tensor(feedback).reshape(n,T);h=torch.zeros(n,2,16);memory=[]
 for j in range(T):
  v=fb[:,j];a=torch.stack([(v==0).float(),(v==1).float(),(v==2).float(),torch.full((n,),float(j==0)),torch.full((n,),float(j!=0))],1)
  z=c.eden.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16);h=torch.where((c.eden.gate(a)>0)[:,:,None],z,h)
  memory.append(c.reader(torch.cat((h.flatten(1),torch.tensor([[0.,1.]]).expand(n,-1)),1)).argmax(1))
 decoded=torch.stack(memory,1);assert ((decoded>=0)&(decoded<=2)).all()
 def delayed(z):return torch.cat((torch.full((n,1),.5),z[:,:-1].float()),1)
 direct=m(delayed(fb)[:,:,None]);recalled=m(delayed(decoded)[:,:,None])
 # Outcome feedback is revealed only after the current prediction. Compare
 # adaptive readout against the same frozen prior, using a fixed threshold.
 g=torch.Generator().manual_seed(66002);available=torch.rand(n,T,generator=g)<.65;trusted=torch.rand(n,T,generator=g)<.45
 wrong=(torch.rand(n,T,generator=g)<.2)&~trusted
 labels=(correct^wrong).float();delay=3
 variants={}
 for mode in ('naive','weighted'):
  bias=torch.zeros(n);online=[]
  for j in range(T):
   if j>=delay:
    k=j-delay;weight=available[:,k].float()
    if mode=='weighted':weight=weight*torch.where(trusted[:,k],1.,.1)
    bias=(.97*bias+.2*weight*(labels[:,k]-online[k])).clamp(-1.5,1.5)
   base=torch.logit(recalled[:,j].clamp(.001,.999));online.append((base+bias).sigmoid())
  variants[mode]=torch.stack(online,1)
 online=variants['weighted']
 result={}
 for name,keep in [('accept_all',torch.ones_like(correct)),('atlas_direct',direct>=.65),('atlas_eden',recalled>=.65),('naive_delayed',variants['naive']>=.65),('weighted_delayed',online>=.65)]:
  result[name]={'accepted':int(keep.sum()),'correct_accepted':int((keep&correct).sum()),'n':n*T}
 r={'protocol':'atlas-eden-omega-v3','memory_feedback_correct':int((decoded==fb).sum()),'memory_feedback_n':n*T,'atlas_probability_parity_mae':float((direct-recalled).abs().mean()),'frozen_brier':float(((recalled-correct.float())**2).mean()),'feedback_available':int(available.sum()),'feedback_wrong':int((available&wrong).sum()),'naive_brier':float(((variants['naive']-correct.float())**2).mean()),'adaptive_brier':float(((online-correct.float())**2).mean()),'results':result,'scope':'frozen neural chain, synthetic delayed clean/corrupt labels; per-stream bounded online bias, missing and noisy correctness labels delayed three steps; evidence-integrity flags simulated, heuristic threshold not calibrated; recommendation only'}
 assert c.pins==[hashlib.sha256(q.read_bytes()).hexdigest() for q in c.paths] and pin==hashlib.sha256(p.read_bytes()).hexdigest()
 print(json.dumps(r),flush=True)
