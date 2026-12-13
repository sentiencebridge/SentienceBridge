"""V115: actual neural Omega, Eden replay readout, Genesis checkpoints. Synthetic only."""
import torch,sys,pathlib,hashlib,json,random,itertools
from torch import nn
from torch.nn import functional as F
root,genroot,edenroot,replayroot,omegaroot,out=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'genesis-source/genesis'))
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from generative_v147 import LM,words
from interference_v39c import HardTrain
torch.set_num_threads(2)
class RelationAttention(nn.Module):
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

def find(root,name):return next(pathlib.Path(root).rglob(name))
ep=find(edenroot,'v39c-3701.pt');rp=find(replayroot,'eden-v114-11403-replay.pt')
base=HardTrain();base.load_state_dict(torch.load(ep,weights_only=True));base.eval()
reader=nn.Sequential(nn.Linear(34,16),nn.Tanh(),nn.Linear(16,3));reader.load_state_dict(torch.load(rp,weights_only=True));reader.eval()
matrices=[m for m in itertools.product(range(3),repeat=4) if (m[0]*m[3]-m[1]*m[2])%3]
random.Random(61001).shuffle(matrices);held=matrices[36:]
rng=random.Random(11504);n=64;truth=[];supports=[]
for _ in range(n):
 m=rng.choice(held);u,v=rng.randrange(3),rng.randrange(3)
 truth.append([3*((m[0]*x+m[1]*y+u)%3)+(m[2]*x+m[3]*y+v)%3 for x,y in itertools.product(range(3),repeat=2)])
 supports.append(rng.sample(range(9),5))
y=torch.tensor(truth);values=torch.tensor([truth[i][j] for i in range(n) for j in supports[i]]);digits=torch.stack((values//3,values%3),1).flatten()
with torch.no_grad():
 h=torch.zeros(len(digits),2,16)
 for op in (0,1):
  a=torch.cat((F.one_hot(digits if op else (digits+1)%3,3).float(),torch.full((len(digits),1),float(op==0)),torch.full((len(digits),1),float(op==1))),1)
  candidate=base.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
  h=torch.where((base.gate(a)>0)[:,:,None],candidate,h)
 decoded=reader(torch.cat((h.flatten(1),F.one_hot(torch.ones(len(digits),dtype=torch.long),2).float()),1)).argmax(1).reshape(-1,2)
 recovered=decoded[:,0]*3+decoded[:,1]
x=torch.zeros(n,9,10);x[:,:,9]=1;mask=torch.ones(n,9,dtype=torch.bool)
for i,ss in enumerate(supports):
 for k,j in enumerate(ss):x[i,j,9]=0;x[i,j,recovered[i*5+k]]=1;mask[i,j]=False
places=['grove','river','tower'];reports=[]
for seed,gs in ((61002,14701),(61003,14702)):
 op=find(omegaroot,f'omega-v8-{seed}.pt');gp=find(genroot,f'g19-{gs}.pt');paths=[ep,rp,op,gp];pins=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
 omega=RelationAttention();omega.load_state_dict(torch.load(op,weights_only=True));omega.eval()
 g=torch.load(gp,weights_only=True);lm=LM(len(g['vocab']),g['dim'],g['context']);lm.load_state_dict(g['state']);lm.eval();ix={w:i for i,w in enumerate(g['vocab'])}
 @torch.no_grad()
 def generate(q):
  ids=[2]+[ix.get(w,1) for w in words(q)]+[3];res=[]
  for _ in range(24):
   z=lm(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax())
   if k==4:break
   ids.append(k);res.append(g['vocab'][k])
  return ' '.join(res)
 with torch.no_grad():
  pred=omega(x.flatten(1)).reshape(n,9,9).argmax(-1)
  empty=torch.zeros_like(x);empty[:,:,9]=1
  ablated=omega(empty.flatten(1)).reshape(n,9,9).argmax(-1)
 language=0;faithful=0
 for p,t in zip(pred[mask].tolist(),y[mask].tolist()):
  a,b=divmod(p,3);u,v=divmod(t,3)
  ctx=f'alder was at the {places[(a+1)%3]}. birch is at the {places[b]}. update: alder is at the {places[a]}.'
  answers=[generate(ctx+' where is alder now?'),generate(ctx+' where is birch now?')]
  expected=lambda c,d:[' '.join(words(f'alder is now at the {places[c]}.')),' '.join(words(f'birch is now at the {places[d]}.'))]
  language+=answers==expected(u,v);faithful+=answers==expected(a,b)
 assert pins==[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
 r=dict(protocol='integration-v115',seed=seed,n=int(mask.sum()),memory_correct=int((recovered==values).sum()),memory_n=len(values),neural_correct=int((pred[mask]==y[mask]).sum()),no_memory=int((ablated[mask]==y[mask]).sum()),language_correct=language,faithful_to_prediction=faithful,hashes=pins,caveat='Frozen checkpoint chain, explicitly addressed synthetic support, typed language adapter; no private data or autonomous discovery.')
 print(json.dumps(r),flush=True);reports.append(r)
pathlib.Path(out).write_text(json.dumps(reports,indent=2))
