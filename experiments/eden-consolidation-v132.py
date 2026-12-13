"""V131: frozen checkpoint memory stress test with fixed update budget and frozen gate."""
import torch,sys,pathlib,hashlib,json,copy
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out,checkpoint_root=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from interference_v39c import HardTrain
ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt'));pin=hashlib.sha256(ep.read_bytes()).hexdigest()
base=HardTrain();base.load_state_dict(torch.load(ep,weights_only=True));base.eval()
def episode(seed,n,length,rate=.35):
 g=torch.Generator().manual_seed(seed);initial=torch.randint(3,(n,),generator=g);current=initial.clone();previous=initial.clone();older=initial.clone();oldest=initial.clone();fourth=initial.clone();events=[]
 for t in range(length+1):
  v=initial if t==0 else torch.randint(3,(n,),generator=g);w=torch.zeros(n,dtype=torch.bool) if t==0 else torch.rand(n,generator=g)<(rate[t%len(rate)] if isinstance(rate,list) else rate)
  fourth=torch.where(w,oldest,fourth);oldest=torch.where(w,older,oldest);older=torch.where(w,previous,older);previous=torch.where(w,current,previous);current=torch.where(w,v,current);events.append(torch.cat((F.one_hot(v,3).float(),torch.full((n,1),float(t==0)),w.float()[:,None]),1))
 return torch.stack(events,1),torch.stack((initial,current,(initial+current)%3,(current-initial)%3,previous,older,oldest,fourth),1)
class Consolidator(nn.Module):
 def __init__(self,extra=False):
  super().__init__();self.extra=extra;self.cell=copy.deepcopy(base.cell);self.head=nn.ModuleList([nn.Sequential(nn.Linear(32+16*extra,32),nn.Tanh(),nn.Linear(32,3)) for _ in range(8)])
 def forward(self,x,task):
  n=x.size(0);h=torch.zeros(n,2,16);prev=torch.zeros(n,16);prev2=torch.zeros(n,16);prev3=torch.zeros(n,16)
  for a in x.unbind(1):
   cand=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
   with torch.no_grad():mask=(base.gate(a)>0)[:,:,None]
   if self.extra==3:prev3=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,prev2,prev3))
   if self.extra>=2:prev2=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,prev,prev2))
   if self.extra:prev=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,h[:,1],prev))
   h=torch.where(mask,cand,h)
  return torch.stack([head(torch.cat([h.flatten(1)]+([prev] if self.extra else [])+([prev2] if self.extra>=2 else [])+([prev3] if self.extra==3 else []),1)) for head in self.head],1)[torch.arange(n),task]
# Query-conditioned addressing over a bounded rolling history, with explicit recency feature.
# Values are encoded by the frozen V130 recurrent cell; no task-specific decoder per age.
class Reader(nn.Module):
 def __init__(self):
  super().__init__();self.key=nn.Sequential(nn.Linear(3,32),nn.Tanh(),nn.Linear(32,1));self.read=nn.Linear(16,3)
 def forward(self,bank,valid,age):
  r=torch.arange(bank.shape[1]).float()[None,:].expand(bank.size(0),-1)/15
  q=age.float()[:,None].expand_as(r)/15
  f=torch.stack((r,q,(r-q).abs()),-1);score=self.key(f).squeeze(-1).masked_fill(~valid,-1e4);a=score.softmax(-1)
  return self.read((a[:,:,None]*bank).sum(1)),a
@torch.no_grad()
def history(cell,seed,n,length,rate,cap=32):
 g=torch.Generator().manual_seed(seed);bank=torch.zeros(n,cap,16);values=torch.zeros(n,cap,dtype=torch.long);valid=torch.zeros(n,cap,dtype=torch.bool);h=torch.zeros(n,2,16)
 for t in range(length+1):
  v=torch.randint(3,(n,),generator=g);w=torch.ones(n,dtype=torch.bool) if t==0 else torch.rand(n,generator=g)<rate
  a=torch.cat((F.one_hot(v,3).float(),torch.full((n,1),float(t==0)),(w&(t!=0)).float()[:,None]),1)
  cand=cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16);h=torch.where((base.gate(a)>0)[:,:,None],cand,h)
  bank=torch.where(w[:,None,None],torch.cat((h[:,1:2],bank[:,:-1]),1),bank);values=torch.where(w[:,None],torch.cat((v[:,None],values[:,:-1]),1),values);valid=torch.where(w[:,None],torch.cat((torch.ones(n,1,dtype=torch.bool),valid[:,:-1]),1),valid)
 return bank,valid,values
reports=[]
for seed in (11503,11504):
 torch.manual_seed(seed);p=next(pathlib.Path(checkpoint_root).rglob(f'eden-v130-{seed}-shared_cell-3.pt'));hsh=hashlib.sha256(p.read_bytes()).hexdigest();m=Consolidator(3);m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 bank,valid,values=history(m.cell,13200,1024,64,.65);r=Reader();opt=torch.optim.Adam(r.parameters(),lr=.003)
 for step in range(700):
  idx=torch.randint(1024,(64,));age=torch.randint(8,(64,));logit,a=r(bank[idx],valid[idx],age);loss=F.cross_entropy(logit,values[idx,age])-.2*a[torch.arange(64),age].clamp_min(1e-8).log().mean();opt.zero_grad();loss.backward();opt.step()
 results={}
 for name,length,rate,ages in [('trained_offsets',256,.35,range(8)),('unseen_offsets',256,.35,range(8,16)),('long_dense',1024,.8,range(16)),('long_sparse',1536,.1,range(16))]:
  bk,va,vs=history(m.cell,13201+length,128,length,rate);correct=address=n=0
  with torch.no_grad():
   for k in ages:
    age=torch.full((128,),k);logit,att=r(bk,va,age);mask=va[:,k];correct+=int(((logit.argmax(1)==vs[:,k])&mask).sum());address+=int(((att.argmax(1)==k)&mask).sum());n+=int(mask.sum())
  results[name]=dict(correct=correct,address_correct=address,n=n)
 report=dict(seed=seed,results=results,scope='frozen V130 cell, explicit bounded write ledger and recency features; supervised neural address reader, unseen age range not trained')
 print(json.dumps(report),flush=True);reports.append(report);torch.save(r.state_dict(),pathlib.Path(out)/f'eden-v132-reader-{seed}.pt');assert hsh==hashlib.sha256(p.read_bytes()).hexdigest()
assert pin==hashlib.sha256(ep.read_bytes()).hexdigest()
pathlib.Path(out,'report.json').write_text(json.dumps(reports,indent=2))
