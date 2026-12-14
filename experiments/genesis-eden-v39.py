"""V39: narrow Genesis transfer decoder for predicted Kronos experiential relations.
No answer string is passed at inference. Train with structured facts only; held compositions excluded."""
import torch,random,json,sys,hashlib
from torch import nn
from torch.nn import functional as F
from pathlib import Path
WORDS=['<pad>','<start>','<end>','plant','a','b','increased','decreased','remained','unchanged','from','the','first','second','third','fourth','fifth','sixth','trial','to','.']
IX={w:i for i,w in enumerate(WORDS)}
ORD=WORDS[12:18]
def target(q,r):
 a,b,p=q
 s=['plant','ab'[p]]+(['decreased'] if r==0 else ['remained','unchanged'] if r==1 else ['increased'])+['from','the',ORD[a],'trial','to','the',ORD[b],'trial','.','<end>']
 return [IX[v] for v in s]
class BridgeDecoder(nn.Module):
 def __init__(self,dim):
  super().__init__();self.emb=nn.Embedding(len(WORDS),dim,padding_idx=0);self.condition=nn.Sequential(nn.Linear(17,96),nn.Tanh(),nn.Linear(96,64));self.dec=nn.GRU(dim,64,batch_first=True);self.head=nn.Linear(64,len(WORDS))
 def state(self,q,r):
  x=torch.cat([F.one_hot(q[:,0],6),F.one_hot(q[:,1],6),F.one_hot(q[:,2],2),F.one_hot(r,3)],1).float()
  return self.condition(x).tanh()[None]
 def forward(self,q,r,a):return self.head(self.dec(self.emb(a),self.state(q,r))[0])
 @torch.no_grad()
 def generate(self,q,r):
  h=self.state(q,r);a=torch.ones((len(q),1),dtype=torch.long);out=[]
  for _ in range(20):
   z,h=self.dec(self.emb(a),h);a=self.head(z).argmax(-1);out.append(a[:,0])
  return torch.stack(out,1).tolist()
def expected(q,r):return target(q,r)
def canonical(seq):
 if 2 not in seq:return seq
 return seq[:seq.index(2)+1]
def audit(model,rows,ablate=False):
 q=torch.tensor([v[:3] for v in rows]);r=torch.tensor([v[3] for v in rows]);given=torch.zeros_like(r) if ablate else r
 got=model.generate(q,given)
 exact=sum(canonical(p)==target(v[:3],v[3]) for p,v in zip(got,rows))
 return dict(n=len(rows),exact=exact)
def train():
 torch.set_num_threads(2);root,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
 rows=[(a,b,p,r) for a in range(6) for b in range(a+1,6) for p in range(2) for r in range(3)]
 held=[v for v in rows if (v[0]+2*v[1]+v[2]+v[3])%4==0];tr=[v for v in rows if v not in held];assert len(tr)+len(held)==90
 for seed in (11503,11504):
  path=next(root.rglob(f'memory-{seed}-copy.pt'));pin=hashlib.sha256(path.read_bytes()).hexdigest();ck=torch.load(path,weights_only=True)
  for arm in ('random','transfer'):
   torch.manual_seed(seed+39001);rng=random.Random(seed+39002);m=BridgeDecoder(ck['dim'])
   if arm=='transfer':m.dec.load_state_dict({k[4:]:v for k,v in ck['state'].items() if k.startswith('dec.')})
   opt=torch.optim.AdamW(m.parameters(),lr=.003)
   for step in range(600):
    rr=rng.choices(tr,k=32);q=torch.tensor([v[:3] for v in rr]);r=torch.tensor([v[3] for v in rr]);ys=[target(v[:3],v[3]) for v in rr];n=max(map(len,ys));y=torch.tensor([v+[0]*(n-len(v)) for v in ys]);a=torch.cat([torch.ones((len(y),1),dtype=torch.long),y[:,:-1]],1)
    loss=F.cross_entropy(m(q,r,a).flatten(0,1),y.flatten(),ignore_index=0);opt.zero_grad();loss.backward();opt.step()
   report=dict(protocol='genesis-v39',seed=seed,arm=arm,train_n=len(tr),held=audit(m,held),relation_ablated=audit(m,held,True),prior_sha256=pin,promotion=False,authority=False,scope='separate structured relation-to-language adapter, not broad language model')
   print(json.dumps(report),flush=True);torch.save(dict(state=m.state_dict(),dim=ck['dim'],words=WORDS,prior_sha256=pin),out/f'bridge-{seed}-{arm}.pt');assert pin==hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':train()
