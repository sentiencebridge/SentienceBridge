"""V125: learned recurrent entity attention, separate expanded response head.
Frozen V124 checkpoints. Synthetic roster and status language only."""
import sys,json,pathlib,random,torch
from torch import nn
from torch.nn import functional as F
from entity_copy_v124 import Encoder,Memory,event,text_for,TEST,digest
from contextual_memory_v121 import data
VOC=['<bos>','<eos>','the','status','of','is','ready','blocked','pending','complete','unknown','currently','i','remember','as','recorded','<copy0>','<copy1>','<copy2>','<copy3>','according','to','my','memory']
def target(e,v,s):return [0,2,3,4,16+e,5,6+v,1,1,1,1] if s==0 else [0,20,21,22,23,16+e,5,6+v,1,1,1]
class Attention(nn.Module):
 def __init__(self):super().__init__();self.rnn=nn.GRU(8,32,batch_first=True);self.read=nn.Linear(32,4)
 def forward(self,x):
  op=F.one_hot(x[:,:,0],4).float();e=F.one_hot(x[:,:,1],4).float();return self.read(self.rnn(torch.cat((op,e),-1))[0])
class Response(nn.Module):
 def __init__(self):super().__init__();self.enc=nn.Linear(11,40);self.emb=nn.Embedding(24,24);self.rnn=nn.GRU(24,40,batch_first=True);self.out=nn.Linear(40,24)
 def forward(self,x,p):return self.out(self.rnn(self.emb(p),self.enc(x).tanh().unsqueeze(0))[0])
def context(e,v,s):return torch.cat((F.one_hot(e,4),F.one_hot(v,5),F.one_hot(s,2)),1).float()
def focus_targets(x):
 f=torch.zeros(len(x),dtype=torch.long);rows=[]
 for t in range(x.shape[1]):
  op=x[:,t,0];e=x[:,t,1];f=torch.where(op<2,e,f);rows.append(torch.where(op==2,e,f))
 return torch.stack(rows,1)
def canonical(x):
 x=x.clone();x[:,:,1]=torch.where(x[:,:,0]==3,0,x[:,:,1]);x[:,:,2]=torch.where(x[:,:,0]==0,x[:,:,2],0);return x
@torch.no_grad()
def gen(m,x):
 p=torch.zeros(len(x),1,dtype=torch.long)
 for _ in range(10):p=torch.cat((p,m(x,p)[:,-1].argmax(-1)[:,None]),1)
 return p[:,1:]
@torch.no_grad()
def assess(enc,mem,att,dec,seed,length):
 r=random.Random(seed);x,y=data(seed,60,length);gold_focus=focus_targets(x);roster=['tulip','maple','cedar','iris'];rows=[];gold=[];gold_e=[];total=0;accepted=0;queries=int((y!=-100).sum())
 for a,b,f in zip(x.tolist(),y.tolist(),gold_focus.tolist()):
  events=[];wanted=[]
  for (op,e,v),answer,ge in zip(a,b,f):
   q=text_for(r,TEST,roster,op,e,v);p=event(enc,q,roster);total+=1
   if p is None:continue
   accepted+=1;events.append(p)
   if answer!=-100 and p[0]>=2:wanted.append((len(events)-1,ge,answer,op-2,p[0]-2))
  if not events:continue
  z=torch.tensor([events]);es=att(z)[0].argmax(-1);vs=mem(z)[0].argmax(-1)
  for k,ge,v,gs,ps in wanted:
   rows.append((int(es[k]),int(vs[k]),ps));gold.append(target(ge,v,gs)[1:]);gold_e.append(ge)
 a=torch.tensor(rows);p=gen(dec,context(*a.T));return dict(turns=total,accepted=accepted,queries=queries,answered=len(a),attention_correct=int((a[:,0]==torch.tensor(gold_e)).sum()),exact=int((p==torch.tensor(gold)).all(1).sum()),faithful=int((p==torch.tensor([target(*z)[1:] for z in rows])).all(1).sum()))
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+125);src=next(pathlib.Path(root).rglob(f'v124-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True);enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval()
  att=Attention();opt=torch.optim.AdamW(att.parameters(),lr=.008);x,_=data(seed+5000,1500,48);y=focus_targets(x);x=canonical(x)
  for _ in range(300):
   j=torch.randint(len(x),(48,));loss=F.cross_entropy(att(x[j]).flatten(0,1),y[j].flatten());opt.zero_grad();loss.backward();opt.step()
  dec=Response();opt=torch.optim.AdamW(dec.parameters(),lr=.01);a=torch.tensor([(e,v,s) for e in range(4) for v in range(5) for s in range(2)]);z=context(*a.T);labels=torch.tensor([target(*r) for r in a.tolist()])
  for _ in range(350):
   loss=F.cross_entropy(dec(z,labels[:,:-1]).flatten(0,1),labels[:,1:].flatten());opt.zero_grad();loss.backward();opt.step()
  att.eval();dec.eval();scores={l:assess(enc,mem,att,dec,seed+825000+l,l) for l in (48,160)}
  assert digest(src)==h
  print(json.dumps(dict(protocol='genesis-v125-attention',seed=seed,scores=scores,source_unchanged=True,authority=False,caveat='Learned recurrent entity selection from predicted events; supplied four-name roster, two response forms, synthetic templates.')),flush=True)
  torch.save(dict(encoder=ck['encoder'],memory=ck['memory'],attention=att.state_dict(),response=dec.state_dict(),source_sha256=h,decoder_sha256=ck['decoder_sha256']),p/f'v125-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
