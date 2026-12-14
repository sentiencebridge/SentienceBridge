"""V9: question-conditioned attention over replay verified Hestia episodes.
Supervised event addressing; learned relation head. No persistent ingestion."""
import sys,json,subprocess,math,torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v11.mjs')),sys.argv[1]],text=True,timeout=90))
def tensors(rows):
 return torch.tensor([r['features'] for r in rows]),torch.tensor([r['question'] for r in rows]),torch.tensor([r['label'] for r in rows])
vocab=torch.load(next(Path(sys.argv[4]).rglob('query-10101.pt')),weights_only=True)['vocab']
def encode(rows):
 return torch.tensor([[vocab.get(w,0) for w in r['text'].split()]+[0]*(24-len(r['text'].split())) for r in rows])
splits={k:(*tensors(v),encode(v)) for k,v in data.items()}
class Reader(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.key=nn.Embedding(6,16);self.query=nn.Embedding(6,16);self.head=nn.Sequential(nn.Linear(6,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,3))
 def forward(self,x,q,ablate=False):
  keys=self.key(x[:,:,2].long());scores=self.query(q[:,:2])@keys.transpose(1,2)/4
  weights=scores.softmax(-1)
  if self.kind=='oracle':weights=F.one_hot(q[:,:2],6).float()
  if self.kind=='last_only':weights=F.one_hot(torch.full_like(q[:,:2],5),6).float()
  v=weights@x[:,:,:2]
  if ablate:v=v.clone();v[:,0]=0
  # Question selects plant; learned comparison uses both values and their difference.
  v=v.gather(2,q[:,2,None,None].expand(-1,2,1)).squeeze(-1)
  a,b=v[:,0],v[:,1];d=b-a
  z=self.head(torch.stack((a,b,d,d.abs(),d.square(),q[:,2].float()),1))
  return z,scores
def bound(e,n):
 if not n or e==n:return 1.
 lo,hi=0.,1.
 for _ in range(45):
  mid=(lo+hi)/2;tail=sum(math.comb(n,k)*mid**k*(1-mid)**(n-k) for k in range(e+1))
  if tail>.05:lo=mid
  else:hi=mid
 return hi
import hashlib
class LanguageQuery(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(vocab)+1,32,padding_idx=0);self.rnn=nn.GRU(32,48,batch_first=True,bidirectional=True);self.attn=nn.Linear(96,3);self.heads=nn.ModuleList([nn.Linear(96,k) for k in (6,6,2)])
 def forward(self,t):
  h=self.rnn(self.emb(t))[0];w=self.attn(h).masked_fill(t[:,:,None]==0,-1e4).softmax(1);v=torch.einsum('btk,btd->bkd',w,h);return [head(v[:,i]) for i,head in enumerate(self.heads)]
# Unsupported examples are generated without changing any real journal.
# Separate training, confirmation and held templates; near negatives share words.
def examples(rows,mode):
 out=[]
 for i,r in enumerate(rows):
  t=r['text'];out.append((r,t,1,'supported'))
  if mode=='train':
   bad=[t.replace('plant a','plant c').replace('plant b','plant c'),t+' and why',t.replace('plant a','both plants').replace('plant b','both plants'),'what was the weather yesterday',t.replace('change','cost').replace('compare','buy'),t+' predict next trial']
  elif mode=='confirm':
   bad=[t.replace('plant a','plant d').replace('plant b','plant d'),t+' explain why',t.replace('plant a','plant a and b').replace('plant b','plant a and b'),'what is the temperature outside',t+' forecast the next trial']
  else:
   bad=[t.replace('plant a','plant z').replace('plant b','plant z'),t+' and explain the cause',t.replace('plant a','both plant a and plant b').replace('plant b','both plant a and plant b'),'who is the president',t+' will it change tomorrow',t.replace('first','seventh').replace('second','seventh').replace('third','seventh').replace('fourth','seventh').replace('fifth','seventh').replace('sixth','seventh')]
  for j,v in enumerate(bad):
   if v!=t:out.append((r,v,0,'negative-'+str(j)))
 return out
sets={k:examples(v,'train' if k=='train' else 'confirm' if k in ('pilot','confirm') else 'held') for k,v in data.items()}
# Fit vocabulary from training only; unknown token is distinct from padding.
sv={w:i+2 for i,w in enumerate(sorted({w for _,t,_,_ in sets['train'] for w in t.split()}))}
def stensor(rows):
 return torch.tensor([[sv.get(w,1) for w in t.split()][:32]+[0]*max(0,32-len(t.split())) for _,t,_,_ in rows])
class Scope(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(sv)+2,24,padding_idx=0);self.rnn=nn.GRU(24,32,batch_first=True,bidirectional=True);self.head=nn.Linear(64,1)
 def forward(self,t):
  h=self.rnn(self.emb(t))[0];m=t.ne(0);return self.head((h*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)).squeeze(1)
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);root=Path(sys.argv[3]);qroot=Path(sys.argv[4])
for seed,prior_seed,qseed in ((11101,9091,10101),(11102,9092,10102)):
 torch.manual_seed(seed);m=Scope();opt=torch.optim.AdamW(m.parameters(),lr=.003)
 p=next(root.rglob(f'attention-{prior_seed}.pt'));qp=next(qroot.rglob(f'query-{qseed}.pt'));pins=[hashlib.sha256(v.read_bytes()).hexdigest() for v in (p,qp)]
 reader=Reader('attention');reader.load_state_dict(torch.load(p,weights_only=True)['state']);reader.eval()
 qmodel=LanguageQuery();qc=torch.load(qp,weights_only=True);assert qc['vocab']==vocab;qmodel.load_state_dict(qc['state']);qmodel.eval()
 assert qc['reader_sha256']==pins[0]
 t=stensor(sets['train']);y=torch.tensor([v for _,_,v,_ in sets['train']]).float();g=torch.Generator().manual_seed(seed+1)
 # Balance supported and unsupported training batches.
 pos=torch.where(y==1)[0];neg=torch.where(y==0)[0]
 for step in range(700):
  ids=torch.cat((pos[torch.randint(len(pos),(24,),generator=g)],neg[torch.randint(len(neg),(24,),generator=g)]));loss=F.binary_cross_entropy_with_logits(m(t[ids]),y[ids]);opt.zero_grad();loss.backward();opt.step()
 @torch.no_grad()
 def measure(name,threshold):
  rows=sets[name];x,q,truth=tensors([r for r,_,_,_ in rows]);t=encode([dict(text=s) for _,s,_,_ in rows]);y=torch.tensor([v for _,_,v,_ in rows]).bool()
  h=qmodel(t);pred=torch.stack([z.argmax(1) for z in h],1);z,_=reader(x,pred);joint=(pred==q).all(1)&(z.argmax(1)==truth)
  prob=m(stensor(rows)).sigmoid();keep=(prob>=threshold)&(pred[:,0]<pred[:,1])
  # Unknown tokens are allowed in the scope classifier, but not the frozen query model.
  known=torch.tensor([all(w in vocab for w in s.split()) for _,s,_,_ in rows]);keep &= known
  posn=int(y.sum());negn=int((~y).sum());accepted=int((keep&y).sum());false=int((keep&~y).sum());err=int((keep&y&~joint).sum())
  return dict(supported_n=posn,unsupported_n=negn,supported_accepted=accepted,supported_correct=int((keep&y&joint).sum()),unsupported_accepted=false,accepted_errors=err+false,accepted_total=accepted+false,unsupported_upper=bound(false,negn),groups={k:{'n':sum(g==k for _,_,_,g in rows),'accepted':int((keep&torch.tensor([g==k for _,_,_,g in rows])).sum())} for k in sorted(set(g for _,_,_,g in rows))})
 options=[(v,measure('pilot',v)) for v in (.5,.7,.8,.9,.95,.98,.99)]
 eligible=[(v,r) for v,r in options if r['supported_accepted']>=96 and r['unsupported_accepted']==0 and r['accepted_errors']==0]
 chosen=max(eligible,key=lambda p:p[1]['supported_accepted'])[0] if eligible else None
 confirm=measure('confirm',chosen) if chosen is not None else None;confirmed=bool(confirm and confirm['unsupported_upper']<=.02 and confirm['accepted_errors']==0 and confirm['supported_accepted']>=96)
 report=dict(protocol='kronos-v11',seed=seed,threshold=chosen,confirmation=confirm,confirmed=confirmed,held=measure('held',chosen if chosen is not None else .99),paraphrase=measure('paraphrase',chosen if chosen is not None else .99),authority=False,ingestion=False,scope='synthetic supported and unsupported templates; lexical guard plus learned scope classifier; shared underlying episodes within negative groups, no independent-binomial claim across variants; no open-domain guarantee')
 # Bound above is descriptive only; correlated negative variants share underlying episodes.
 print(json.dumps(report),flush=True);assert pins==[hashlib.sha256(v.read_bytes()).hexdigest() for v in (p,qp)]
 torch.save(dict(state=m.state_dict(),vocab=sv,prior_pins=pins),out/f'scope-{seed}.pt')
