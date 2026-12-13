"""V43 learned entity and value heads from raw lexical features; frozen V39c memory.
Names and values belong to a fixed training vocabulary; held-out pairings and word orders."""
import sys,json,pathlib,random,hashlib,re,zlib,torch
from torch import nn
from torch.nn import functional as F
from interference_v39c import HardTrain
from text_routing_v42 import cases,FORMS,HELD,NAMES,VALUES
def vec(q):
 x=torch.zeros(512)
 for w in re.findall('[a-z]+',q.lower()):x[zlib.crc32(w.encode())%512]+=1
 return x/max(1.,float(x.norm()))
class Extract(nn.Module):
 def __init__(self):super().__init__();self.op=nn.Linear(512,3);self.entity=nn.Linear(512,4);self.value=nn.Linear(512,3)
 def forward(self,x):return self.op(x),self.entity(x),self.value(x)
@torch.no_grad()
def score(base,router,x,y):
 features=torch.stack([vec(HELD[o].format(e=NAMES[e],v=VALUES[v])) for e in range(4) for v in range(3) for o in range(3)])
 op,en,va=router(features);pred=torch.stack((en.argmax(-1),va.argmax(-1),op.argmax(-1)),1)[(x[:,:,0]*3+x[:,:,1])*3+x[:,:,2]]
 h=torch.zeros(len(x),4,2,16);idx=torch.arange(len(x))
 for t in range(x.shape[1]):
  e,v,op=pred[:,t].T;z=torch.cat((F.one_hot(v,3).float(),(op==0).float()[:,None],(op==1).float()[:,None]),1)
  old=h[idx,e];candidate=base.cell(z[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(-1,2,16);g=base.gate(z)>0;h[idx,e]=torch.where(g[:,:,None],candidate,old)
 out=base.read(h).argmax(-1)
 return dict(events=x.shape[0]*x.shape[1],event_exact=int((pred==x).all(-1).sum()),entity_exact=int((pred[:,:,0]==x[:,:,0]).sum()),value_exact=int((pred[:,:,1]==x[:,:,1]).sum()),pairs=int((out==y).all(-1).sum()),total_pairs=y.shape[0]*4,complete=int((out==y).all(-1).all(-1).sum()),sequences=len(x))
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (3701,3702):
  torch.manual_seed(seed+43);src=next(pathlib.Path(root).rglob(f'v39c-{seed}.pt'));before=hashlib.sha256(src.read_bytes()).hexdigest();base=HardTrain();base.load_state_dict(torch.load(src,weights_only=True));base.eval();m=Extract();opt=torch.optim.AdamW(m.parameters(),lr=.03)
  rows=[(vec(f.format(e=NAMES[e],v=VALUES[v])),o,e,v) for o in range(3) for f in FORMS[o] for e in range(4) for v in range(3) if (e+v)%3!=0];a=torch.stack([r[0] for r in rows]);labels=torch.tensor([r[1:] for r in rows])
  for _ in range(400):
   loss=sum(F.cross_entropy(z,labels[:,i]) for i,z in enumerate(m(a)));opt.zero_grad();loss.backward();opt.step()
  m.eval();scores={l:score(base,m,*cases(seed+430000+l,100,l)) for l in (128,1024)};assert hashlib.sha256(src.read_bytes()).hexdigest()==before
  print(json.dumps(dict(protocol='eden-v43-extraction',seed=seed,scores=scores,authority=False,caveat='Fixed entity and value vocabulary; withheld combinations and sentence forms; no open-world entity discovery.')),flush=True);torch.save(dict(extractor=m.state_dict(),source_sha256=before),p/f'v43-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
