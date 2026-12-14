"""V9: question-conditioned attention over replay verified Hestia episodes.
Supervised event addressing; learned relation head. No persistent ingestion."""
import sys,json,subprocess,math,torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v10.mjs')),sys.argv[1]],text=True,timeout=90))
def tensors(rows):
 return torch.tensor([r['features'] for r in rows]),torch.tensor([r['question'] for r in rows]),torch.tensor([r['label'] for r in rows])
vocab={w:i+1 for i,w in enumerate(sorted({w for r in data['train'] for w in r['text'].split()}))}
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
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);root=Path(sys.argv[3])
for seed,prior_seed in ((10101,9091),(10102,9092)):
 torch.manual_seed(seed);m=LanguageQuery();opt=torch.optim.AdamW(m.parameters(),lr=.003)
 path=next(root.rglob(f'attention-{prior_seed}.pt'));pin=hashlib.sha256(path.read_bytes()).hexdigest()
 reader=Reader('attention');reader.load_state_dict(torch.load(path,weights_only=True)['state']);reader.eval();reader.requires_grad_(False)
 x,q,y,t=splits['train'];g=torch.Generator().manual_seed(seed+1)
 for step in range(1200):
  ids=torch.randint(len(t),(48,),generator=g);heads=m(t[ids]);loss=sum(F.cross_entropy(h,q[ids,i]) for i,h in enumerate(heads));opt.zero_grad();loss.backward();opt.step()
 @torch.no_grad()
 def evaluate(name,threshold=0.,ablate=False):
  x,q,y,t=splits[name];heads=m(t);probs=[h.softmax(1) for h in heads];pred=torch.stack([p.argmax(1) for p in probs],1);conf=torch.stack([p.max(1).values for p in probs],1).min(1).values
  z,s=reader(x,pred,ablate);p=z.softmax(-1);confidence=torch.minimum(conf,p.max(1).values);keep=(confidence>=threshold)&(pred[:,0]<pred[:,1])&(t.ne(0).sum(1)>0)
  correct=p.argmax(1)==y;query=(pred==q).all(1);n=int(keep.sum());e=int((keep&~(correct&query)).sum())
  return dict(n=len(y),query_correct=int(query.sum()),answer_correct=int(correct.sum()),joint_correct=int((correct&query).sum()),accepted=n,errors=e,upper=bound(e,n))
 options=[(v,evaluate('pilot',v)) for v in (.34,.5,.6,.7,.8,.9,.95,.98)]
 eligible=[(v,r) for v,r in options if r['accepted']>=40 and r['errors']/r['accepted']<=.075]
 chosen=max(eligible,key=lambda p:p[1]['accepted'])[0] if eligible else None
 confirm=evaluate('confirm',chosen) if chosen is not None else None;confirmed=bool(confirm and confirm['upper']<=.075)
 report=dict(protocol='kronos-v10',seed=seed,prior_sha256=pin,held=evaluate('held'),paraphrase=evaluate('paraphrase'),earlier_removed=evaluate('held',ablate=True),threshold=chosen,confirmation=confirm,confirmed=confirmed,selective_held=evaluate('held',chosen) if confirmed else None,selective_paraphrase=evaluate('paraphrase',chosen) if confirmed else None,authority=False,ingestion=False,scope='synthetic templated language; separate supervised query decoder and frozen V9 reader; no general natural-language guarantee')
 print(json.dumps(report),flush=True);assert pin==hashlib.sha256(path.read_bytes()).hexdigest()
 torch.save(dict(state=m.state_dict(),vocab=vocab,reader_sha256=pin),out/f'query-{seed}.pt')
