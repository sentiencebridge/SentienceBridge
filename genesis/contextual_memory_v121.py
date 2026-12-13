"""V121: recurrent learned entity-state memory, synthetic four-slot dialogues.
V120b checkpoint and original decoder retained separately. No open-domain claim."""
import sys,random,json,pathlib,torch
from torch import nn
from torch.nn import functional as F
from frozen_lexical_v116 import digest
from semantic_intent_v117 import Semantic,decoder_hash
from contextual_dialogue_v120b import Context,evaluate
import compositional_intent_v119 as v
# Structured events: update value, switch focus, query explicit entity, query current.
# Learned GRU per slot with shared parameters; focus tracked by separate recurrent cell.
class Memory(nn.Module):
 def __init__(self):
  super().__init__();self.cell=nn.GRUCell(7,24);self.focus=nn.GRUCell(5,24);self.read=nn.Linear(24,5);self.who=nn.Linear(24,4)
 def forward(self,x):
  b,t,_=x.shape;h=torch.zeros(b,4,24,device=x.device);f=torch.zeros(b,24,device=x.device);out=[]
  for i in range(t):
   z=x[:,i];op=z[:,0].long();e=z[:,1].long();val=z[:,2].long()
   mask=F.one_hot(e,4).float();value=F.one_hot(val,5).float()
   upd=(op==0).float()[:,None]*mask
   inp=torch.cat((value[:,None,:].expand(-1,4,-1),upd[:,:,None],torch.ones_like(upd[:,:,None])),2)
   h=self.cell(inp.reshape(-1,7),h.reshape(-1,24)).reshape(b,4,24)
   f=self.focus(torch.cat((mask*(op<2)[:,None],(op<2).float()[:,None]),1),f)
   logits=self.read(h);weights=self.who(f);selected=torch.where((op==3)[:,None],weights,mask*20)
   out.append((logits*selected.softmax(-1)[:,:,None]).sum(1))
  return torch.stack(out,1)
def data(seed,n,length):
 r=random.Random(seed);xs=[];ys=[]
 for _ in range(n):
  values=[4]*4;focus=0;x=[];y=[]
  for t in range(length):
   op=r.choices(range(4),[4,2,2,2])[0];e=r.randrange(4);value=r.randrange(4)
   if op==0:values[e]=value;focus=e
   if op==1:focus=e
   x.append([op,e,value]);y.append(values[focus if op==3 else e] if op>=2 else -100)
  xs.append(x);ys.append(y)
 return torch.tensor(xs),torch.tensor(ys)
def score(m,x,y):
 with torch.no_grad():
  p=m(x).argmax(-1);q=y!=-100;return dict(total=int(q.sum()),correct=int((p[q]==y[q]).sum()),dialogues=int(((p==y)|~q).all(1).sum()),n=len(x))
def main(root,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+121);src=next(pathlib.Path(root).rglob(f'v120b-{seed}.pt'));before=digest(src);ck=torch.load(src,map_location='cpu',weights_only=True)
  d=Semantic();d.load_state_dict(ck['decoder_state']);d.eval();assert decoder_hash(d)==ck['decoder_sha256']
  f=v.Compositional();f.load_state_dict(ck['frozen_state']);f.eval();ctx=Context();ctx.load_state_dict(ck['context_state']);ctx.eval();ret,_=evaluate(ctx,f,ck['threshold'],d)
  m=Memory();opt=torch.optim.AdamW(m.parameters(),lr=.008);x,y=data(seed,1536,18)
  for i in range(450):
   j=torch.randint(len(x),(48,));loss=F.cross_entropy(m(x[j]).flatten(0,1),y[j].flatten(),ignore_index=-100);opt.zero_grad();loss.backward();opt.step()
  m.eval();short=score(m,*data(seed+100000,200,18));long=score(m,*data(seed+200000,200,48))
  assert before==digest(src) and decoder_hash(d)==ck['decoder_sha256']
  print(json.dumps(dict(protocol='genesis-v121-memory',seed=seed,short=short,long=long,retained=ret,decoder_unchanged=True,authority=False,caveat='Structured four-slot events, learned GRU memory, not raw text or independent entity discovery.')),flush=True)
  torch.save(dict(seed=seed,source_sha256=before,decoder_sha256=ck['decoder_sha256'],memory=m.state_dict()),p/f'v121-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
