"""V45 learned focus retrieval in interleaved memory streams. Frozen V43 extraction and V39c storage.
Synthetic explicit reference and pronoun events, supplied roster; no open-domain claims."""
import sys,json,pathlib,torch,random,hashlib
from torch import nn
from torch.nn import functional as F
from interference_v39c import HardTrain
from roster_transfer_v44 import parse,ROSTER
from text_extraction_v43 import Extract
from text_routing_v42 import VALUES,HELD
def data(seed,n,length):
 r=random.Random(seed);x=[];y=[]
 for _ in range(n):
  focus=0;rows=[];targets=[]
  for t in range(length):
   op=r.randrange(3);e=r.randrange(4)
   if t<4:op=0;e=t
   if op==0:focus=e
   rows.append([op,e if op!=2 else 0]);targets.append(e if op==1 else focus)
  x.append(rows);y.append(targets)
 return torch.tensor(x),torch.tensor(y)
class Focus(nn.Module):
 def __init__(self):super().__init__();self.gru=nn.GRU(7,24,batch_first=True);self.out=nn.Linear(24,4)
 def forward(self,x):return self.out(self.gru(torch.cat((F.one_hot(x[:,:,0],3),F.one_hot(x[:,:,1],4)),dim=-1).float())[0])
@torch.no_grad()
def evaluate(base,m,extract,seed,length):
 x,y=data(seed,64,length);r=random.Random(seed+1);events=[];values=[]
 for row in x.tolist():
  ev=[];val=[];focus=0
  for t,(op,e) in enumerate(row):
   v=r.randrange(3);val.append(v)
   if op==0:
    focus=e;parsed=parse(extract,HELD[0 if t<4 else 1].format(e=ROSTER[e],v=VALUES[v]));ev.append(parsed)
   else:ev.append([-1,-1,-1])
  events.append(ev);values.append(val)
 ev=torch.tensor(events);val=torch.tensor(values);xx=x.clone();xx[:,:,1]=torch.where(xx[:,:,0]==0,ev[:,:,0],xx[:,:,1]);pred=m(xx).argmax(-1);h=torch.zeros(len(x),4,2,16);cur=torch.full((len(x),4),-1);idx=torch.arange(len(x));n=correct=0
 for t in range(length):
  write=ev[:,t,0]>=0;i=idx[write];e=ev[write,t,0];v=ev[write,t,1];op=ev[write,t,2]
  if len(i):
   z=torch.cat((F.one_hot(v,3).float(),(op==0).float()[:,None],(op==1).float()[:,None]),1);old=h[i,e];cand=base.cell(z[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(-1,2,16);h[i,e]=torch.where((base.gate(z)>0)[:,:,None],cand,old);cur[i,x[write,t,1]]=val[write,t]
  q=x[:,t,0]!=0;g=cur[idx[q],y[q,t]];p=base.read(h[idx[q],pred[q,t]])[:,1].argmax(-1);valid=g>=0;n+=int(valid.sum());correct+=int((p[valid]==g[valid]).sum())
 return dict(turns=x.shape[0]*length,focus_correct=int((pred==y).sum()),queries=n,correct=correct)
def main(root,extract,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (3701,3702):
  torch.manual_seed(seed+45);a=next(pathlib.Path(root).rglob(f'v39c-{seed}.pt'));b=next(pathlib.Path(extract).rglob(f'v43-{seed}.pt'));hashes=[hashlib.sha256(z.read_bytes()).hexdigest() for z in (a,b)];base=HardTrain();base.load_state_dict(torch.load(a,weights_only=True));base.eval();ext=Extract();ext.load_state_dict(torch.load(b,weights_only=True)['extractor']);ext.eval();m=Focus();opt=torch.optim.AdamW(m.parameters(),lr=.008);x,y=data(seed+45,1024,48)
  for _ in range(300):
   j=torch.randint(len(x),(32,));loss=F.cross_entropy(m(x[j]).flatten(0,1),y[j].flatten());opt.zero_grad();loss.backward();opt.step()
  m.eval();scores={l:evaluate(base,m,ext,seed+450000+l,l) for l in (128,512)};assert hashes==[hashlib.sha256(z.read_bytes()).hexdigest() for z in (a,b)]
  print(json.dumps(dict(protocol='eden-v45-focus-retrieval',seed=seed,scores=scores,authority=False,caveat='Supplied structured query types and roster; learned focus over synthetic events; frozen memory.')),flush=True);torch.save(m.state_dict(),p/f'v45-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
