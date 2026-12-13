"""V124: learned slot-copy token generation grounded in frozen V123 memory.
Entity roster is supplied, not discovered. Pointer emits one of four roster indices."""
import sys,json,pathlib,random,torch
from torch import nn
from torch.nn import functional as F
from memory_response_v123 import Encoder,Memory,event,text_for,TEST,Response,generate
from contextual_memory_v121 import data
from frozen_lexical_v116 import digest
VOC=['<bos>','<eos>','the','status','of','is','ready','blocked','pending','complete','unknown','currently','i','remember','as','recorded','<copy0>','<copy1>','<copy2>','<copy3>']
def target(e,v,style):
 return [0,2,3,4,16+e,5,6+v,1,1] if style==0 else [0,12,13,16+e,14,6+v,1,1,1]
class CopyResponse(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Linear(11,40);self.emb=nn.Embedding(20,24);self.gru=nn.GRU(24,40,batch_first=True);self.words=nn.Linear(40,16);self.pointer=nn.Linear(40,4)
 def forward(self,x,p):
  z,_=self.gru(self.emb(p),self.enc(x).tanh().unsqueeze(0));return torch.cat((self.words(z),self.pointer(z)),dim=-1)
@torch.no_grad()
def decode(m,x):
 p=torch.zeros(len(x),1,dtype=torch.long)
 for _ in range(8):p=torch.cat((p,m(x,p)[:,-1].argmax(-1)[:,None]),1)
 return p[:,1:]
def context(e,v,s):return torch.cat((F.one_hot(e,4),F.one_hot(v,5),F.one_hot(s,2)),1).float()
def evaluate(m,enc,mem,seed,length):
 r=random.Random(seed);xx,yy=data(seed,80,length);rows=[];labels=[];goldcopy=[];style=[];total=0;recognized=0
 roster=['willow','fennec','ember','opal'];focus=0
 for a,b in zip(xx.tolist(),yy.tolist()):
  events=[];wanted=[];focus=0
  for (op,e,val),y in zip(a,b):
   q=text_for(r,TEST,roster,op,e,val);p=event(enc,q,roster);total+=1
   if p is not None:recognized+=1;events.append(p)
   if op<2:focus=e
   if y!=-100:wanted.append((len(events)-1,e if op==2 else focus,y,op-2))
  z=mem(torch.tensor([events]))[0].argmax(-1)
  for k,e,y,s in wanted:
   rows.append((e,int(z[k]),s));labels.append(target(e,y,s)[1:]);goldcopy.append(16+e);style.append(s)
 a=torch.tensor(rows);p=decode(m,context(*a.T));gold=torch.tensor(labels)
 return dict(turns=total,recognized=recognized,queries=len(a),exact=int((p==gold).all(1).sum()),entity_copy=int((p==torch.tensor(goldcopy)[:,None]).any(1).sum()),memory_correct=int((a[:,1]==torch.tensor([row[5] if s==0 else row[4] for row,s in zip(labels,style)])-6).sum()),faithful=int((p==torch.tensor([target(*r)[1:] for r in rows])).all(1).sum()))
def main(root,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+124);src=next(pathlib.Path(root).rglob(f'v123-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True)
  enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval()
  m=CopyResponse();opt=torch.optim.AdamW(m.parameters(),lr=.01);a=torch.tensor([(e,v,s) for e in range(4) for v in range(5) for s in range(2)]);x=context(*a.T);y=torch.tensor([target(*r) for r in a.tolist()])
  for _ in range(400):
   loss=F.cross_entropy(m(x,y[:,:-1]).flatten(0,1),y[:,1:].flatten());opt.zero_grad();loss.backward();opt.step()
  m.eval()
  with torch.no_grad():scores={l:evaluate(m,enc,mem,seed+624000+l,l) for l in (48,80,120)}
  assert digest(src)==h
  print(json.dumps(dict(protocol='genesis-v124-copy',seed=seed,scores=scores,source_unchanged=True,authority=False,caveat='Learned slot token selection; supplied roster, symbolic focus index, two response styles, five semantic states. No arbitrary entity discovery.')),flush=True)
  torch.save(dict(encoder=ck['encoder'],memory=ck['memory'],response=ck['response'],copy_response=m.state_dict(),source_sha256=h,decoder_sha256=ck['decoder_sha256']),p/f'v124-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
