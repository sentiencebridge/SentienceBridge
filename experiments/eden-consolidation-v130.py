"""V130: historical memory under shifted write frequency with fixed update budget and frozen gate."""
import torch,sys,pathlib,hashlib,json,copy
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from interference_v39c import HardTrain
ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt'));pin=hashlib.sha256(ep.read_bytes()).hexdigest()
base=HardTrain();base.load_state_dict(torch.load(ep,weights_only=True));base.eval()
def episode(seed,n,length,rate=.35):
 g=torch.Generator().manual_seed(seed);initial=torch.randint(3,(n,),generator=g);current=initial.clone();previous=initial.clone();older=initial.clone();oldest=initial.clone();fourth=initial.clone();events=[]
 for t in range(length+1):
  v=initial if t==0 else torch.randint(3,(n,),generator=g);w=torch.zeros(n,dtype=torch.bool) if t==0 else torch.rand(n,generator=g)<rate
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
x,y=episode(11501,256,16);ex,ey=episode(13002,128,768,.10)
def score(m,xx=ex,yy=ey):
 with torch.no_grad():return [int((m(xx,torch.full((128,),i)).argmax(1)==yy[:,i]).sum()) for i in range(8)]
dense_x,dense_y=episode(13003,128,768,.80)
reports=[]
for seed in (11506,11507,11508):
 for extra in (2,3):
  torch.manual_seed(seed);first=Consolidator(extra);o=torch.optim.Adam(first.parameters(),lr=.002);g=torch.Generator().manual_seed(seed)
  for _ in range(80):
   i=torch.randint(256,(16,),generator=g);t=torch.zeros(16,dtype=torch.long);loss=F.cross_entropy(first(x[i],t),y[i,0]);o.zero_grad();loss.backward();o.step()
  before=score(first)
  for mode in ('shared_cell',):
   replay_count=8 if mode!='shared_no_replay' else 0
   m=copy.deepcopy(first)
   if mode=='frozen_cell':
    for p in m.cell.parameters():p.requires_grad_(False)
   o=torch.optim.Adam([{'params':m.cell.parameters(),'lr':.002},{'params':m.head.parameters(),'lr':.002}]);g=torch.Generator().manual_seed(seed+1)
   for _ in range(250):
    i=torch.randint(256,(16,),generator=g);t=torch.ones(16,dtype=torch.long)
    if replay_count:i[-replay_count:]=torch.randint(64,(replay_count,),generator=g);t[-replay_count:]=0
    loss=F.cross_entropy(m(x[i],t),y[i,t]);
    o.zero_grad();loss.backward()
    o.step()
   middle=score(m)
   for _ in range(200):
    i=torch.randint(256,(16,),generator=g);t=torch.full((16,),2,dtype=torch.long)
    if replay_count:t[-8:-4]=0;t[-4:]=1
    loss=F.cross_entropy(m(x[i],t),y[i,t]);o.zero_grad();loss.backward();o.step()
   third=score(m)
   for _ in range(250):
    i=torch.randint(256,(16,),generator=g);t=torch.full((16,),3,dtype=torch.long)
    if replay_count:t[-9:-6]=0;t[-6:-3]=1;t[-3:]=2
    loss=F.cross_entropy(m(x[i],t),y[i,t]);o.zero_grad();loss.backward();o.step()
   fourth=score(m)
   for _ in range(250):
    i=torch.randint(256,(16,),generator=g);t=torch.full((16,),4,dtype=torch.long);t[-8:]=torch.arange(4).repeat(2)
    loss=F.cross_entropy(m(x[i],t),y[i,t]);o.zero_grad();loss.backward();o.step()
   fifth=score(m)
   for _ in range(300):
    i=torch.randint(256,(16,),generator=g);t=torch.full((16,),5,dtype=torch.long);t[-10:]=torch.arange(5).repeat(2)
    loss=F.cross_entropy(m(x[i],t),y[i,t]);o.zero_grad();loss.backward();o.step()
   sixth=score(m)
   for _ in range(300):
    i=torch.randint(256,(16,),generator=g);t=torch.full((16,),6,dtype=torch.long);t[-12:]=torch.arange(6).repeat(2)
    loss=F.cross_entropy(m(x[i],t),y[i,t]);o.zero_grad();loss.backward();o.step()
   seventh=score(m)
   for _ in range(300):
    i=torch.randint(256,(16,),generator=g);t=torch.full((16,),7,dtype=torch.long);t[-7:]=torch.arange(7)
    loss=F.cross_entropy(m(x[i],t),y[i,t]);o.zero_grad();loss.backward();o.step()
   r=dict(seed=seed,seventh=seventh,sixth=sixth,fifth=fifth,extra=extra,fourth=fourth,third=third,middle=middle,mode=mode,replay_count=replay_count,n_per_task=128,before=before,after=score(m),dense=score(m,dense_x,dense_y),cell_changed=any(not torch.equal(v,first.cell.state_dict()[k]) for k,v in m.cell.state_dict().items()))
   print(json.dumps(r),flush=True);reports.append(r);torch.save(m.state_dict(),pathlib.Path(out)/f'eden-v130-{seed}-{mode}-{extra}.pt')
assert pin==hashlib.sha256(ep.read_bytes()).hexdigest()
pathlib.Path(out,'report.json').write_text(json.dumps(dict(protocol='eden-v130',reports=reports,checkpoint_hash=pin,caveat='Eight-task synthetic interference, two versus three explicit historical slots, fresh sparse and dense write histories; task identity supplied.'),indent=2))
