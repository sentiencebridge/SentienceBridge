"""V18: ordered semantic roles and neural relational answer prediction.
Two representations with matched data/budget. Paired counterfactual questions share episodes.
"""
import sys,json,subprocess,torch,math,re
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v18.mjs')),sys.argv[1]],text=True,timeout=120))
vocab={w:i+2 for i,w in enumerate(sorted({w for r in data['train'] for w in r['text'].split()}))}
ORD=['first','second','third','fourth','fifth','sixth'];PROP=['color','shape','daylight']
def pack(rows):
 t=torch.tensor([[vocab.get(w,1) for w in r['text'].split()]+[0]*(24-len(r['text'].split())) for r in rows]);x=torch.tensor([r['events'] for r in rows]).long()
 return t,x,*[torch.tensor([r[k] for r in rows]) for k in ('reference','target','property','operation','label')]
class Model(nn.Module):
 def __init__(self,ordered):
  super().__init__();self.ordered=ordered;self.emb=nn.Embedding(len(vocab)+2,32,padding_idx=0);self.pos=nn.Embedding(24,32);self.enc=nn.Sequential(nn.Linear(32,64),nn.Tanh());self.head=nn.Linear(64,17);self.keys=nn.Embedding(6,24);self.q=nn.Linear(64,48);self.v=nn.Linear(16,32);self.answer=nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,19))
 def forward(self,t,x):
  e=self.emb(t);e=e+self.pos(torch.arange(t.shape[1]))[None] if self.ordered else e
  q=self.enc(e).masked_fill(t[:,:,None]==0,-1e4).max(1).values
  h=self.head(q);ref,tar,p,op=h.split((6,6,3,2),1)
  # Learn soft attention to each memory role independently.
  v=self.v(torch.cat([F.one_hot(x[:,:,0],2),F.one_hot(x[:,:,1],6),F.one_hot(x[:,:,2],3),F.one_hot(x[:,:,3],5)],-1).float())
  a,b=(self.q(q).reshape(-1,2,24)@self.keys.weight.T).unbind(1)
  c=(a.softmax(1)[:,:,None]*v).sum(1);d=(b.softmax(1)[:,:,None]*v).sum(1)
  return ref,tar,p,op,self.answer(torch.cat([q,c,d],1))
def parse(text):
 # Deliberately narrow independent grammar; no target metadata used.
 for p,prop in enumerate(PROP):
  for a,o in enumerate(ORD):
   if text in (f'what was the {prop} at the {o} observation',f'at the {o} observation tell me the {prop}'):return a,a,p,0
   for b,z in enumerate(ORD):
    if a!=b and text in (f'compare the {z} observation relative to the {o} observation for {prop}',f'for {prop} compare the {z} observation relative to the {o} observation'):return a,b,p,1
 return None
def verify_value(x,a,b,p,op):
 u,v=x[a],x[b]
 if u[0]!=v[0] or (p==2)!=(u[0]==1):return None
 if op==0:return int(u[1] if p==0 else 6+u[2] if p==1 else 9+u[3])
 if p<2:return 17 if u[p+1]==v[p+1] else 18
 return 14 if v[3]<u[3] else 16 if v[3]>u[3] else 15
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
for seed in (18101,18102):
 for arm in ('invariant','ordered'):
  torch.manual_seed(seed);m=Model(arm=='ordered');opt=torch.optim.AdamW(m.parameters(),lr=.003);t,x,*ys=pack(data['train']);g=torch.Generator().manual_seed(seed+1)
  for step in range(850):
   ids=torch.randint(len(t),(48,),generator=g);z=m(t[ids],x[ids]);loss=sum(F.cross_entropy(v,y[ids]) for v,y in zip(z,ys));opt.zero_grad();loss.backward();opt.step()
  @torch.no_grad()
  def audit(name,threshold):
   rows=data[name];t,x,*ys=pack(rows);z=m(t,x);pred=torch.stack([v.argmax(1) for v in z],1);truth=torch.stack(ys,1);conf=torch.stack([v.softmax(1).max(1).values for v in z]).min(0).values
   exact=(pred==truth).all(1);roles=(pred[:,:4]==truth[:,:4]).all(1)
   keep=[];bad=[]
   for i,r in enumerate(rows):
    a,b,p,op,y=pred[i].tolist();parsed=parse(r['text']);v=verify_value(x[i].tolist(),a,b,p,op)
    keep.append(bool(conf[i]>=threshold and parsed==(a,b,p,op) and v==y))
   keep=torch.tensor(keep)
   # Same episode, reversed semantic roles; report both directional questions correct.
   pairs=sum(bool(exact[i+1] and exact[i+2]) for i in range(0,len(rows),3))
   invalid=[dict(r,text=r['text']+' not') for r in rows];it,ix,*_=pack(invalid);iz=m(it,ix);ip=torch.stack([v.argmax(1) for v in iz],1)
   neg=sum(parse(r['text'])==tuple(v[:4]) for r,v in zip(invalid,ip.tolist()))
   errors=int((keep&~exact).sum());clusters=len(rows)//3;errclusters=sum(bool((keep&~exact)[i:i+3].any()) for i in range(0,len(rows),3))
   return dict(n=len(rows),episodes=clusters,singleton_exact=int(exact[::3].sum()),relation_exact=int(exact.sum()-exact[::3].sum()),role_exact=int(roles.sum()),pair_exact=pairs,accepted=int(keep.sum()),errors=errors,error_clusters=errclusters,invalid_n=len(invalid),invalid_accepted=neg)
  opts=[(v,audit('pilot',v)) for v in (.3,.5,.7,.9)]
  eligible=[(v,r) for v,r in opts if r['accepted']>=90 and not r['errors'] and not r['invalid_accepted']]
  chosen=max(eligible,key=lambda u:u[1]['accepted'])[0] if eligible else None
  c=audit('confirm',chosen) if chosen is not None else None;confirmed=bool(c and c['accepted']>=90 and c['errors']==0 and c['invalid_accepted']==0)
  print(json.dumps(dict(protocol='kronos-v18',seed=seed,arm=arm,threshold=chosen,confirmation=c,confirmed=confirmed,held=audit('held',chosen if chosen is not None else .5),authority=False,ingestion=False,scope='narrow ordered reference/target comparisons; exact deterministic grammar verifier; same episode pairs correlated; held template and color-shape combinations; no broad language guarantee')),flush=True)
  torch.save(dict(state=m.state_dict(),vocab=vocab,ordered=m.ordered),out/f'relation-{seed}-{arm}.pt')
