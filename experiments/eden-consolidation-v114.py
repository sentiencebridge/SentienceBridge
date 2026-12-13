"""V114: train neural consolidation readout with bounded experience replay.
Frozen Eden recurrent representations; synthetic task labels only."""
import torch,sys,pathlib,hashlib,json,copy
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from interference_v39c import HardTrain
ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt'));pin=hashlib.sha256(ep.read_bytes()).hexdigest()
base=HardTrain();base.load_state_dict(torch.load(ep,weights_only=True));base.eval()
@torch.no_grad()
def features(seed,n,length):
 g=torch.Generator().manual_seed(seed);old=torch.randint(3,(n,),generator=g);cur=old.clone();h=torch.zeros(n,2,16)
 for t in range(length+1):
  if t==0:v=old;write=torch.zeros(n,dtype=torch.bool)
  else:
   v=torch.randint(3,(n,),generator=g);write=torch.rand(n,generator=g)<.35;cur=torch.where(write,v,cur)
  a=torch.cat((F.one_hot(v,3).float(),torch.full((n,1),float(t==0)),write.float()[:,None]),1)
  cand=base.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
  h=torch.where((base.gate(a)>0)[:,:,None],cand,h)
 return h.flatten(1),old,cur
def dataset(seed,n,length):
 h,old,cur=features(seed,n,length)
 # Task context separates original location from latest location. Shared neural readout.
 return [(torch.cat((h,F.one_hot(torch.full((n,),i),2).float()),1),y) for i,y in enumerate((old,cur))]
train=dataset(11401,512,64);test=dataset(11402,256,256);reports=[]
def score(m):
 with torch.no_grad():return [int((m(x).argmax(1)==y).sum()) for x,y in test]
for seed in (11403,11404):
 torch.manual_seed(seed);initial=nn.Sequential(nn.Linear(34,16),nn.Tanh(),nn.Linear(16,3))
 first=copy.deepcopy(initial);opt=torch.optim.Adam(first.parameters(),lr=.01);g=torch.Generator().manual_seed(seed)
 for _ in range(120):
  i=torch.randint(512,(32,),generator=g);x,y=train[0];loss=F.cross_entropy(first(x[i]),y[i]);opt.zero_grad();loss.backward();opt.step()
 before=score(first)
 for mode in ('sequential','replay'):
  m=copy.deepcopy(first);o=torch.optim.Adam(m.parameters(),lr=.01);g=torch.Generator().manual_seed(seed+1)
  for _ in range(120):
   i=torch.randint(512,(32,),generator=g);x,y=train[1];xx,yy=x[i],y[i]
   if mode=='replay':
    j=torch.randint(128,(16,),generator=g);xx=torch.cat((xx[:16],train[0][0][j]));yy=torch.cat((yy[:16],train[0][1][j]))
   loss=F.cross_entropy(m(xx),yy);o.zero_grad();loss.backward();o.step()
  r=dict(seed=seed,mode=mode,n_per_task=256,before=before,after=score(m),weights_changed=any(not torch.equal(v,first.state_dict()[k]) for k,v in m.state_dict().items()))
  print(json.dumps(r),flush=True);reports.append(r);torch.save(m.state_dict(),pathlib.Path(out)/f'eden-v114-{seed}-{mode}.pt')
assert pin==hashlib.sha256(ep.read_bytes()).hexdigest()
pathlib.Path(out,'report.json').write_text(json.dumps(dict(protocol='eden-v114',checkpoint_hash=pin,reports=reports,caveat='Trainable contextual readout over frozen addressed memory, synthetic replay, not autonomous consolidation or recurrent weight adaptation.'),indent=2))
