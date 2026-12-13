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
def data(episodes,mode='neural',rng=None):
 x=torch.zeros(len(episodes),9,10);y=torch.tensor([r[0] for r in episodes]); mask=torch.zeros(len(episodes),9,dtype=torch.bool)
 for i,(truth,support,query) in enumerate(episodes):
  x[i,:,9]=1;mask[i,query]=True
  for j in support:
   value=truth[j]
   if mode=='empty':continue
   if mode=='corrupt':value=(value+1)%9
   if mode=='one_error' and j==support[0]:value=(value+1)%9
   if mode=='mixed' and j==support[0] and rng.random()<.5:value=(value+rng.randrange(1,9))%9
   if mode=='neural':value=3*decoded[value//3]+decoded[value%3]
   x[i,j,9]=0;x[i,j,value]=1
 return x.flatten(1),y,mask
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
  # Robust aggregation of anchor predictions; drop one extreme per candidate.
  masked=absolute.masked_fill(valid[:,:,None,None]==0,float('nan'))
  return torch.nanmedian(masked,dim=1).values.nan_to_num(0).reshape(b,81)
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
 model=RelationAttention()
 seen=[episode(random.Random(seed*2000+i),train) for i in range(256)]
 initial={k:v.detach().clone() for k,v in model.state_dict().items()};before=evaluate(model,ev);before_seen=evaluate(model,seen);opt=torch.optim.AdamW(model.parameters(),lr=.002)
 for step in range(1000):
  x,y,mask=data([episode(rng,train) for _ in range(64)],'mixed',rng)
  logits=model(x).reshape(-1,9,9);loss=F.cross_entropy(logits[mask],y[mask]);opt.zero_grad();loss.backward();opt.step()
 after=evaluate(model,ev);report=dict(seed=seed,n=1024,before=before,after=after,seen_before=before_seen,seen_after=evaluate(model,seen),no_memory=evaluate(model,ev,'empty'),one_error=evaluate(model,ev,'one_error'),corrupted=evaluate(model,ev,'corrupt'),symbolic=symbolic(ev),symbolic_one_error=symbolic(ev,True),weights_changed=any(not torch.equal(initial[k],v) for k,v in model.state_dict().items()))
 print(json.dumps(report),flush=True);reports.append(report);torch.save(model.state_dict(),pathlib.Path(out)/f'omega-v9-{seed}.pt')
assert hashlib.sha256(ep.read_bytes()).hexdigest()==pin
pathlib.Path(out,'report.json').write_text(json.dumps(dict(protocol='omega-v9',train_matrices=len(train),held_matrices=len(held),neural_memory_decoded=decoded,eden_hash=pin,reports=reports,caveat='Median anchor aggregation and mixed clean/corrupted support training. Same held-out rule families and budget, explicit modulo-three coordinates. No open-ended discovery.'),indent=2))
