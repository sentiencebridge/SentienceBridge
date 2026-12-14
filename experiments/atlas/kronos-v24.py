"""V24: learned natural-language sequential experience query; structured-input comparator."""
import sys,json,subprocess,torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v24.mjs')),sys.argv[1]],text=True,timeout=120))
ord=['first','second','third','fourth','fifth','sixth'];props=['color','shape','daylight']
def rows(split):
 out=[]
 for i,r in enumerate(v for v in data[split] if 'series' in v):
  ix=r['series']['indices'];p=r['property'];a,b,c=[ord[j] for j in ix];pr=props[p]
  forms=[f'compare {pr} across {a} {b} {c} observations',f'across {a} {b} {c} observations compare {pr}']
  q=f'compare observations {a} {b} {c} across {pr}' if split=='held' else forms[i%2]
  out.append((q,r['events'],ix,p,r['series']['relations']+[r['series']['endpoint']]))
 return out
train=rows('train');vocab={w:i+2 for i,w in enumerate(sorted({w for q,*_ in train for w in q.split()}))}
def pack(rs):
 t=torch.tensor([[vocab.get(w,1) for w in q.split()]+[0]*(12-len(q.split())) for q,*_ in rs])
 x=torch.tensor([r[1] for r in rs]);idx=torch.tensor([r[2] for r in rs]);p=torch.tensor([r[3] for r in rs]);y=torch.tensor([r[4] for r in rs]);assert (y>=0).all()
 v=torch.cat([F.one_hot(x[:,:,0],2),F.one_hot(x[:,:,1],6),F.one_hot(x[:,:,2],3),F.one_hot(x[:,:,3],5)],-1).float()
 return t,v,idx,p,y
class SequenceNet(nn.Module):
 def __init__(self,pairwise=False):
  super().__init__();self.pairwise=pairwise;self.emb=nn.Embedding(len(vocab)+2,32,padding_idx=0);self.text=nn.GRU(32,48,batch_first=True);self.roles=nn.Linear(48,18);self.prop=nn.Linear(48,3);self.events=nn.Sequential(nn.Linear(16,32),nn.Tanh());self.reason=nn.GRU(35,48,batch_first=True);self.relate=nn.Linear(48,5);self.endpoint=nn.Linear(48,5);self.pair=nn.Sequential(nn.Linear(99,48),nn.Tanh(),nn.Linear(48,5))
 def forward(self,t,x,structured=None):
  h=self.text(self.emb(t))[0][torch.arange(len(t)),t.ne(0).sum(1)-1];r=self.roles(h).reshape(-1,3,6);p=self.prop(h)
  if structured is None:a=r.softmax(-1);b=p.softmax(-1)
  else:a=F.one_hot(structured[0],6).float();b=F.one_hot(structured[1],3).float()
  v=a@self.events(x);v=torch.cat((v,b[:,None].expand(-1,3,-1)),-1)
  z=self.reason(v)[0];y=torch.cat((self.relate(z[:,1:]),self.endpoint(z[:,-1])[:,None]),1)
  if self.pairwise:
   u=a@self.events(x);pairs=[(0,1),(1,2),(0,2)]
   y=torch.stack([self.pair(torch.cat((u[:,i],u[:,j],u[:,j]-u[:,i],b),1)) for i,j in pairs],1)
  return r,p,y
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
t,x,ix,p,y=pack(train)
for seed in (23101,23102,23103):
 for arm in ('language','pairwise_language'):
  torch.manual_seed(seed);m=SequenceNet(arm=='pairwise_language');opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(seed+1)
  for _ in range(450):
   ids=torch.randint(len(t),(48,),generator=g);a,b,c=m(t[ids],x[ids],(ix[ids],p[ids]) if arm=='structured_control' else None)
   loss=F.cross_entropy(c.reshape(-1,5),y[ids].flatten())
   if arm!='structured_control':loss=loss+F.cross_entropy(a.reshape(-1,6),ix[ids].flatten())+F.cross_entropy(b,p[ids])
   opt.zero_grad();loss.backward();opt.step()
  m.eval()
  with torch.no_grad():
   for split in ('confirm','held'):
    a,b,c,d,e=pack(rows(split));r,pr,z=m(a,b,(c,d) if arm=='structured_control' else None);ok=z.argmax(-1)==e
    print(json.dumps(dict(protocol='kronos-v24',seed=seed,arm=arm,split=split,n=len(e),sequence_exact=int(ok.all(1).sum()),adjacent_exact=int(ok[:,:2].all(1).sum()),endpoint_exact=int(ok[:,2].sum()),role_exact=int((r.argmax(-1)==c).all(1).sum()) if arm!='structured_control' else None,property_exact=int((pr.argmax(-1)==d).sum()) if arm!='structured_control' else None,updates=450,authority=False,ingestion=False,scope='language arm receives text and all six events, no gold property or indices at inference; matched 450 updates; pairwise relational inductive bias vs recurrent language baseline; held wording unseen in training')),flush=True)
  torch.save(dict(state=m.state_dict(),vocab=vocab),out/f'series-{seed}-{arm}.pt')
