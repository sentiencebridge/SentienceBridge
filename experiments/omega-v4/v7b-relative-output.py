"""V6: episodic neural acquisition over withheld affine rule families, not open-ended discovery."""
import itertools,random,json,sys,pathlib,hashlib,torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from interference_v39c import HardTrain
ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt')); pin=hashlib.sha256(ep.read_bytes()).hexdigest()
memory=HardTrain();memory.load_state_dict(torch.load(ep,weights_only=True));memory.eval()
with torch.no_grad():
 v=torch.arange(3);h=torch.zeros(3,2,16)
 for op in (0,1):
  a=torch.cat((F.one_hot(v if op else torch.zeros_like(v),3).float(),torch.full((3,1),float(op==0)),torch.full((3,1),float(op==1))),1)
  candidate=memory.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
  h=torch.where((memory.gate(a)>0)[:,:,None],candidate,h)
 decoded=memory.read(h).argmax(-1)[:,1].tolist()
assert len(decoded)==3
matrices=[m for m in itertools.product(range(3),repeat=4) if (m[0]*m[3]-m[1]*m[2])%3]
random.Random(61001).shuffle(matrices); train=matrices[:36]; held=matrices[36:]
assert set(train).isdisjoint(held)
def mapping(m,u,v):return [3*((m[0]*x+m[1]*y+u)%3)+(m[2]*x+m[3]*y+v)%3 for x,y in itertools.product(range(3),repeat=2)]
rules=[mapping(m,u,v) for m in matrices for u,v in itertools.product(range(3),repeat=2)]
def episode(rng,ms):
 m=rng.choice(ms);u,v=rng.randrange(3),rng.randrange(3);truth=mapping(m,u,v);support=rng.sample(range(9),5);query=[q for q in range(9) if q not in support];return truth,support,query
def data(episodes,mode='neural'):
 x=torch.zeros(len(episodes),9,10);y=torch.tensor([r[0] for r in episodes]); mask=torch.zeros(len(episodes),9,dtype=torch.bool)
 for i,(truth,support,query) in enumerate(episodes):
  x[i,:,9]=1;mask[i,query]=True
  for j in support:
   value=truth[j]
   if mode=='empty':continue
   if mode=='corrupt':value=(value+1)%9
   if mode=='neural':value=3*decoded[value//3]+decoded[value%3]
   x[i,j,9]=0;x[i,j,value]=1
 return x.flatten(1),y,mask
class RelativeOutput(nn.Module):
 def __init__(self):
  super().__init__()
  coords=torch.tensor(list(itertools.product(range(3),repeat=2)))
  delta=(coords[None,:,:]-coords[:,None,:])%3
  d=delta[:,:,0]*3+delta[:,:,1]
  self.register_buffer('delta',d)
  self.register_buffer('rel',F.one_hot(d,9).float())
  self.phi=nn.Sequential(nn.Linear(18,64),nn.GELU(),nn.Linear(64,64),nn.GELU())
  self.head=nn.Sequential(nn.Linear(73,96),nn.GELU(),nn.Linear(96,9))
 def forward(self,x):
  x=x.reshape(-1,9,10);b=x.size(0);valid=1-x[:,:,9];v=x[:,:,:9].argmax(-1)
  outdiff=self.delta[v[:,:,None],v[:,None,:]]
  rel=torch.cat((self.rel[None].expand(b,-1,-1,-1),F.one_hot(outdiff,9).float()),-1)
  mask=valid[:,:,None]*valid[:,None,:]*(1-torch.eye(9,device=x.device))
  h=(self.phi(rel)*mask[:,:,:,None]).sum(2)/mask.sum(2).clamp_min(1)[:,:,None]
  scores=self.head(torch.cat((h[:,:,None,:].expand(-1,-1,9,-1),self.rel[None].expand(b,-1,-1,-1)),-1))
  # Translate learned output offset into candidate labels relative to each observed anchor.
  offsets=self.delta[v,:][:,:,None,:].expand(-1,-1,9,-1)
  absolute=scores.gather(-1,offsets)
  return ((absolute*valid[:,:,None,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None,None]).reshape(b,81)
def evaluate(model,episodes,mode='neural'):
 x,y,mask=data(episodes,mode)
 with torch.no_grad():
  logits=model(x).reshape(-1,9,9);pred=logits.argmax(-1)
  return int((pred[mask]==y[mask]).sum()),float(F.cross_entropy(logits[mask],y[mask]))
def symbolic(episodes,noisy=False):
 correct=covered=0
 for truth,support,query in episodes:
  obs=[truth[j] for j in support]
  if noisy:obs[0]=(obs[0]+1)%9
  costs=[sum(r[j]!=o for j,o in zip(support,obs)) for r in rules];best=min(costs);candidates=[r for r,c in zip(rules,costs) if c==best]
  for q in query:
   v={r[q] for r in candidates}
   if len(v)==1:covered+=1;correct+=next(iter(v))==truth[q]
 return dict(correct=correct,covered=covered)
reports=[]
for seed in (61002,61003):
 torch.manual_seed(seed);rng=random.Random(seed);ev=[episode(random.Random(seed*1000+i),held) for i in range(256)]
 model=RelativeOutput()
 initial={k:v.detach().clone() for k,v in model.state_dict().items()};before=evaluate(model,ev);opt=torch.optim.AdamW(model.parameters(),lr=.002)
 for step in range(1000):
  x,y,mask=data([episode(rng,train) for _ in range(64)])
  logits=model(x).reshape(-1,9,9);loss=F.cross_entropy(logits[mask],y[mask]);opt.zero_grad();loss.backward();opt.step()
 after=evaluate(model,ev);report=dict(seed=seed,n=1024,before=before,after=after,no_memory=evaluate(model,ev,'empty'),corrupted=evaluate(model,ev,'corrupt'),symbolic=symbolic(ev),symbolic_one_error=symbolic(ev,True),weights_changed=any(not torch.equal(initial[k],v) for k,v in model.state_dict().items()))
 print(json.dumps(report),flush=True);reports.append(report);torch.save(model.state_dict(),pathlib.Path(out)/f'omega-v7b-{seed}.pt')
assert hashlib.sha256(ep.read_bytes()).hexdigest()==pin
pathlib.Path(out,'report.json').write_text(json.dumps(dict(protocol='omega-v7b',train_matrices=len(train),held_matrices=len(held),neural_memory_decoded=decoded,eden_hash=pin,reports=reports,caveat='Relative input and output coordinates use explicit modulo-three structure; neural offset prediction is learned; identical V6 training budget and evaluation split. Synthetic only.'),indent=2))
