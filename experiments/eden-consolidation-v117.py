"""V115: adapt recurrent memory cell and shared readout with replay; frozen gate."""
import torch,sys,pathlib,hashlib,json,copy
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from interference_v39c import HardTrain
ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt'));pin=hashlib.sha256(ep.read_bytes()).hexdigest()
base=HardTrain();base.load_state_dict(torch.load(ep,weights_only=True));base.eval()
def episode(seed,n,length):
 g=torch.Generator().manual_seed(seed);initial=torch.randint(3,(n,),generator=g);current=initial.clone();events=[]
 for t in range(length+1):
  v=initial if t==0 else torch.randint(3,(n,),generator=g);w=torch.zeros(n,dtype=torch.bool) if t==0 else torch.rand(n,generator=g)<.35
  current=torch.where(w,v,current);events.append(torch.cat((F.one_hot(v,3).float(),torch.full((n,1),float(t==0)),w.float()[:,None]),1))
 return torch.stack(events,1),torch.stack((initial,current),1)
class Consolidator(nn.Module):
 def __init__(self):
  super().__init__();self.cell=copy.deepcopy(base.cell);self.head=nn.Sequential(nn.Linear(34,16),nn.Tanh(),nn.Linear(16,3))
 def forward(self,x,task):
  n=x.size(0);h=torch.zeros(n,2,16)
  for a in x.unbind(1):
   cand=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
   with torch.no_grad():mask=(base.gate(a)>0)[:,:,None]
   h=torch.where(mask,cand,h)
  return self.head(torch.cat((h.flatten(1),F.one_hot(task,2).float()),1))
x,y=episode(11501,256,16);ex,ey=episode(11502,128,128)
def score(m):
 with torch.no_grad():return [int((m(ex,torch.full((128,),i)).argmax(1)==ey[:,i]).sum()) for i in range(2)]
reports=[]
for seed in (11503,11504):
 torch.manual_seed(seed);first=Consolidator();o=torch.optim.Adam(first.parameters(),lr=.002);g=torch.Generator().manual_seed(seed)
 for _ in range(80):
  i=torch.randint(256,(16,),generator=g);t=torch.zeros(16,dtype=torch.long);loss=F.cross_entropy(first(x[i],t),y[i,0]);o.zero_grad();loss.backward();o.step()
 before=score(first)
 for mode in ('sequential','replay','projected'):
  m=copy.deepcopy(first);o=torch.optim.Adam([{'params':m.cell.parameters(),'lr':.002},{'params':m.head.parameters(),'lr':.002}]);g=torch.Generator().manual_seed(seed+1)
  for _ in range(100):
   i=torch.randint(256,(16,),generator=g);t=torch.ones(16,dtype=torch.long)
   if mode=='replay':i[8:]=torch.randint(64,(8,),generator=g);t[8:]=0
   loss=F.cross_entropy(m(x[i],t),y[i,t]);
   o.zero_grad();loss.backward()
   if mode=='projected':
    params=list(m.parameters());new=[p.grad.detach().clone() for p in params];o.zero_grad()
    j=torch.randint(64,(16,),generator=g);r=F.cross_entropy(m(x[j],torch.zeros(16,dtype=torch.long)),y[j,0]);r.backward()
    ref=[p.grad.detach().clone() for p in params];dot=sum((a*b).sum() for a,b in zip(new,ref));norm=sum(b.square().sum() for b in ref).clamp_min(1e-12)
    for p,a,b in zip(params,new,ref):p.grad=a-torch.minimum(dot,torch.zeros_like(dot))*b/norm
   o.step()
  r=dict(seed=seed,mode=mode,n_per_task=128,before=before,after=score(m),cell_changed=any(not torch.equal(v,first.cell.state_dict()[k]) for k,v in m.cell.state_dict().items()))
  print(json.dumps(r),flush=True);reports.append(r);torch.save(m.state_dict(),pathlib.Path(out)/f'eden-v117-{seed}-{mode}.pt')
assert pin==hashlib.sha256(ep.read_bytes()).hexdigest()
pathlib.Path(out,'report.json').write_text(json.dumps(dict(protocol='eden-v117',reports=reports,checkpoint_hash=pin,caveat='Gradient projection against sampled past task gradients, A-GEM-inspired; Adam update not guaranteed to preserve prior loss. Synthetic only.'),indent=2))
