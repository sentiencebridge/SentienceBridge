"""V40: transferred structured decoder with two output styles and held fact compositions.
No response text at inference. Narrow closed-vocabulary language experiment."""
import torch,random,json,sys,hashlib
from torch import nn
from torch.nn import functional as F
from pathlib import Path
WORDS=['<pad>','<start>','<end>','plant','a','b','increased','decreased','remained','unchanged','from','the','first','second','third','fourth','fifth','sixth','trial','to','.',',']
IX={w:i for i,w in enumerate(WORDS)}
ORD=WORDS[12:18]
def target(q,r,style=0):
 a,b,p=q
 s=['plant','ab'[p]]+(['decreased'] if r==0 else ['remained','unchanged'] if r==1 else ['increased'])+['from','the',ORD[a],'trial','to','the',ORD[b],'trial','.','<end>']
 if style==1:s=['from','the',ORD[a],'trial','to','the',ORD[b],'trial',',','plant','ab'[p]]+(['decreased'] if r==0 else ['remained','unchanged'] if r==1 else ['increased'])+['.','<end>']
 return [IX[v] for v in s]
class BridgeDecoder(nn.Module):
 def __init__(self,dim):
  super().__init__();self.emb=nn.Embedding(len(WORDS),dim,padding_idx=0);self.condition=nn.Sequential(nn.Linear(19,96),nn.Tanh(),nn.Linear(96,64));self.dec=nn.GRU(dim,64,batch_first=True);self.head=nn.Linear(64,len(WORDS))
 def state(self,q,r,style):
  x=torch.cat([F.one_hot(q[:,0],6),F.one_hot(q[:,1],6),F.one_hot(q[:,2],2),F.one_hot(r,3),F.one_hot(style,2)],1).float()
  return self.condition(x).tanh()[None]
 def forward(self,q,r,style,a):return self.head(self.dec(self.emb(a),self.state(q,r,style))[0])
 @torch.no_grad()
 def generate(self,q,r,style):
  h=self.state(q,r,style);a=torch.ones((len(q),1),dtype=torch.long);out=[]
  for _ in range(24):
   z,h=self.dec(self.emb(a),h);a=self.head(z).argmax(-1);out.append(a[:,0])
  return torch.stack(out,1).tolist()
def canonical(seq):
 return seq[:seq.index(2)+1] if 2 in seq else seq
def audit(m,rows,ablate=False):
 q=torch.tensor([v[:3] for v in rows]);r=torch.tensor([v[3] for v in rows]);style=torch.tensor([v[4] for v in rows]);given=torch.zeros_like(r) if ablate else r
 got=m.generate(q,given,style);exact=[canonical(p)==target(v[:3],v[3],v[4]) for p,v in zip(got,rows)]
 return dict(n=len(rows),exact=sum(exact),style0=sum(ok for ok,v in zip(exact,rows) if v[4]==0),style1=sum(ok for ok,v in zip(exact,rows) if v[4]==1))
def train():
 torch.set_num_threads(2);root,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
 rows=[(a,b,p,r) for a in range(6) for b in range(a+1,6) for p in range(2) for r in range(3)]
 held=[v for v in rows if (3*v[0]+v[1]+2*v[2]+v[3])%4==1];tr=[v for v in rows if v not in held]
 # Held style/fact combinations: style 1 has additional disjoint compositions.
 train_rows=[(*v,k) for v in tr for k in range(2) if k==0 or (v[0]+v[1]+v[2]+v[3])%3!=0]
 test_rows=[(*v,k) for v in held for k in range(2)];style_held=[(*v,1) for v in tr if (*v,1) not in train_rows]
 for seed in (11503,11504):
  path=next(root.rglob(f'bridge-{seed}-transfer.pt'));pin=hashlib.sha256(path.read_bytes()).hexdigest();ck=torch.load(path,weights_only=True)
  for arm in ('random','transfer'):
   torch.manual_seed(seed+40001);rng=random.Random(seed+40002);m=BridgeDecoder(ck['dim'])
   if arm=='transfer':
    old=ck['state'];m.dec.load_state_dict({k[4:]:v for k,v in old.items() if k.startswith('dec.')})
    with torch.no_grad():
     m.emb.weight[:len(ck['words'])].copy_(old['emb.weight']);m.head.weight[:len(ck['words'])].copy_(old['head.weight']);m.head.bias[:len(ck['words'])].copy_(old['head.bias'])
     m.condition[0].weight[:,:17].copy_(old['condition.0.weight']);m.condition[0].bias.copy_(old['condition.0.bias']);m.condition[2].load_state_dict({k.split('.')[-1]:v for k,v in old.items() if k.startswith('condition.2.')})
   opt=torch.optim.AdamW(m.parameters(),lr=.002)
   for step in range(750):
    rr=rng.choices(train_rows,k=32);q=torch.tensor([v[:3] for v in rr]);r=torch.tensor([v[3] for v in rr]);style=torch.tensor([v[4] for v in rr]);ys=[target(v[:3],v[3],v[4]) for v in rr];n=max(map(len,ys));y=torch.tensor([v+[0]*(n-len(v)) for v in ys]);a=torch.cat([torch.ones((len(y),1),dtype=torch.long),y[:,:-1]],1)
    loss=F.cross_entropy(m(q,r,style,a).flatten(0,1),y.flatten(),ignore_index=0);opt.zero_grad();loss.backward();opt.step()
   report=dict(protocol='genesis-v40',seed=seed,arm=arm,train_n=len(train_rows),held=audit(m,test_rows),held_style=audit(m,style_held),relation_ablated=audit(m,test_rows,True),prior_sha256=pin,promotion=False,authority=False,scope='two output styles, 2 entities, 6 trials, structured inputs; no general-language claim')
   print(json.dumps(report),flush=True);torch.save(dict(state=m.state_dict(),dim=ck['dim'],words=WORDS,prior_sha256=pin),out/f'bridge-{seed}-{arm}.pt');assert pin==hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':train()
