"""V9: question-conditioned attention over replay verified Hestia episodes.
Supervised event addressing; learned relation head. No persistent ingestion."""
import sys,json,subprocess,math,torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v12.mjs')),sys.argv[1]],text=True,timeout=90))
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
# Matched hard negatives use familiar tokens; never count correlated variants as independent.
def examples(rows,mode):
 out=[]
 for i,r in enumerate(rows):
  a,b,p=r['question'];e,l=['first','second','third','fourth','fifth','sixth'][a],['first','second','third','fourth','fifth','sixth'][b];n='ab'[p]
  if mode=='train':
   good=[r['text'],f'between the {e} and {l} trials how did plant {n} change',f'for plant {n} compare the {e} trial with the {l} trial']
   bad=[f'compare plant {n} from the {e} trial to the {e} trial',f'compare plant {n} from the {l} trial to the {e} trial',f'compare plant a and plant b between the {e} and {l} trials',f'compare the {e} and {l} trials',f'compare plant {n} from the trial to the {l} trial']
  elif mode=='confirm':
   good=[r['text'],f'for plant {n} compare the {e} trial with the {l} trial']
   bad=[f'how did plant {n} change from the {l} trial to the {e} trial',f'compare plant a and plant b from the {e} to the {l} trial',f'what change from the {e} trial to the {l} trial',f'compare plant {n} from the {e} to the {e} trial']
  else:
   good=[r['text'],f'what change between the {e} and {l} trials for plant {n}']
   bad=[f'between the {l} and {e} trials how did plant {n} change',f'what change for plant a and plant b from the {e} to the {l} trial',f'from the {e} trial to the {l} trial what change',f'for plant {n} compare the {l} trial with the {l} trial',f'compare plant {n} between the {e} and seventh trials']
  out.extend((i,r,t,1) for t in good);out.extend((i,r,t,0) for t in bad)
 return out
sets={k:examples(v,'train' if k=='train' else 'confirm' if k in ('pilot','confirm') else 'held') for k,v in data.items()}
sv={w:i+2 for i,w in enumerate(sorted({w for _,_,t,_ in sets['train'] for w in t.split()}))}
def stensor(rows):
 return torch.tensor([[sv.get(w,1) for w in t.split()]+[0]*(32-len(t.split())) for _,_,t,_ in rows])
class Scope(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(sv)+2,24,padding_idx=0);self.rnn=nn.GRU(24,32,batch_first=True,bidirectional=True);self.head=nn.Linear(64,1)
 def forward(self,t):
  h=self.rnn(self.emb(t))[0];mask=t.ne(0);return self.head((h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)).squeeze(1)
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);root=Path(sys.argv[3]);qroot=Path(sys.argv[4])
import importlib.util
spec=importlib.util.spec_from_file_location('bridge',sys.argv[5]);bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
broot=Path(sys.argv[6])
for seed,prior_seed,qseed,gseed in ((12101,9091,10101,11503),(12102,9092,10102,11504)):
 torch.manual_seed(seed);m=Scope();opt=torch.optim.AdamW(m.parameters(),lr=.003)
 p=next(root.rglob(f'attention-{prior_seed}.pt'));qp=next(qroot.rglob(f'query-{qseed}.pt'));bp=next(broot.rglob(f'bridge-{gseed}-transfer.pt'));pins=[hashlib.sha256(v.read_bytes()).hexdigest() for v in (p,qp,bp)]
 reader=Reader('attention');reader.load_state_dict(torch.load(p,weights_only=True)['state']);reader.eval()
 qc=torch.load(qp,weights_only=True);qmodel=LanguageQuery();qmodel.load_state_dict(qc['state']);qmodel.eval();assert qc['reader_sha256']==pins[0]
 bc=torch.load(bp,weights_only=True);decoder=bridge.BridgeDecoder(bc['dim']);decoder.load_state_dict(bc['state']);decoder.eval()
 t=stensor(sets['train']);y=torch.tensor([v for _,_,_,v in sets['train']]).float();g=torch.Generator().manual_seed(seed+1)
 pos=torch.where(y==1)[0];neg=torch.where(y==0)[0]
 for step in range(900):
  ids=torch.cat((pos[torch.randint(len(pos),(24,),generator=g)],neg[torch.randint(len(neg),(24,),generator=g)]));loss=F.binary_cross_entropy_with_logits(m(t[ids]),y[ids]);opt.zero_grad();loss.backward();opt.step()
 @torch.no_grad()
 def measure(name,threshold):
  rows=sets[name];x,q,truth=tensors([r for _,r,_,_ in rows]);t=encode([dict(text=s) for _,_,s,_ in rows]);y=torch.tensor([v for _,_,_,v in rows]).bool()
  h=qmodel(t);pred=torch.stack([z.argmax(1) for z in h],1);z,_=reader(x,pred);r=z.argmax(1);joint=(pred==q).all(1)&(r==truth)
  # Frozen V10 can encode unseen words as padding; scope model handles them separately.
  prob=m(stensor(rows)).sigmoid();keep=(prob>=threshold)&(pred[:,0]<pred[:,1])
  lexical=torch.tensor([all(w in vocab for w in s.split()) for _,_,s,_ in rows])
  posn=int(y.sum());negn=int((~y).sum());accepted=int((keep&y).sum());false=int((keep&~y).sum());err=int((keep&y&~joint).sum())
  ids=torch.where(keep&y)[0];generated=decoder.generate(pred[ids],r[ids]) if len(ids) else []
  exact=sum(bridge.canonical(v)==bridge.expected(q[i].tolist(),int(truth[i])) for i,v in zip(ids.tolist(),generated))
  # Treat each underlying episode as a cluster for error-bound calculation.
  badclusters={rows[i][0] for i in torch.where(keep&(~y|~joint))[0].tolist()};nclusters=len(data[name])
  return dict(supported_n=posn,unsupported_n=negn,supported_accepted=accepted,supported_correct=int((keep&y&joint).sum()),generated_exact=exact,unsupported_accepted=false,known_vocab_unsupported_n=int((~y&lexical).sum()),known_vocab_unsupported_accepted=int((~y&lexical&keep).sum()),lexical_only_supported_accepted=int((y&lexical).sum()),lexical_only_unsupported_accepted=int((~y&lexical).sum()),accepted_errors=err+false,episode_clusters=nclusters,error_clusters=len(badclusters),cluster_upper=bound(len(badclusters),nclusters))
 options=[(v,measure('pilot',v)) for v in (.5,.7,.8,.9,.95,.98,.99)]
 eligible=[(v,r) for v,r in options if r['supported_accepted']>=192 and r['accepted_errors']==0]
 chosen=max(eligible,key=lambda p:p[1]['supported_accepted'])[0] if eligible else None
 confirm=measure('confirm',chosen) if chosen is not None else None;confirmed=bool(confirm and confirm['cluster_upper']<=.025 and confirm['accepted_errors']==0 and confirm['supported_accepted']>=192)
 report=dict(protocol='kronos-v12',seed=seed,threshold=chosen,confirmation=confirm,confirmed=confirmed,held=measure('held',chosen if chosen is not None else .99),paraphrase=measure('paraphrase',chosen if chosen is not None else .99),authority=False,ingestion=False,scope='synthetic six-trial questions, frozen V10 query/V9 reasoning and V39 transfer decoder, held templates, cluster-aware error bound; no deployment or general guarantee')
 print(json.dumps(report),flush=True);assert pins==[hashlib.sha256(v.read_bytes()).hexdigest() for v in (p,qp,bp)]
 torch.save(dict(state=m.state_dict(),vocab=sv,prior_pins=pins),out/f'scope-{seed}.pt')
